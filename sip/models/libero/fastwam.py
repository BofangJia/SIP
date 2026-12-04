from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import open_dict

from sip.method import lora
from sip.envs.libero import model_image
from sip.models.codec import Codec
from sip.paths import BASELINE_CODE, TEXT_CACHE

CODE = BASELINE_CODE / "FastWAM"
RELEASE = Path(os.environ["DIFFSYNTH_MODEL_BASE_PATH"]) / "fastwam_release"
CKPT = RELEASE / "libero_optional_idm_2cam224.pt"
STATS = RELEASE / "libero_optional_idm_2cam224_dataset_stats.json"
PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"

BENCH = "libero"
NUM_STEPS = 10
SIGMA_SHIFT = 1.0
ACTION_HORIZON = 32
ACTION_DIM = 7
REPLAN = 10
HISTORY = (1, 1)
IMAGE_HW = (224, 448)
VIDEO_LATENT = (48, 3, 14, 28)
RECORD = VIDEO_LATENT


def load_cfg():
    if str(CODE / "src") not in sys.path:
        sys.path.insert(0, str(CODE / "src"))
    with initialize_config_dir(config_dir=str(CODE / "configs"), version_base=None):
        return compose(
            config_name="sim_libero",
            overrides=["task=libero_optional_idm_2cam224_1e-4", f"ckpt={CKPT}"],
        )


def load_processor(cfg):
    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(STATS)))
    return processor


def load_model(cfg, device: str = "cuda", load_text_encoder: bool = False):
    with open_dict(cfg):
        cfg.model.load_text_encoder = load_text_encoder
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=device)
    model.load_checkpoint(str(CKPT))
    model.wam = "fastwam"
    model.world_blocks = list(model.mot.mixtures["video"].blocks)
    model.lora_targets = lora.TARGETS
    return model.to(device).eval()


def compile_cores(model) -> None:

    model._denoise_video = torch.compile(model._denoise_video, fullgraph=True)
    model._denoise_action_with_video_cache = torch.compile(model._denoise_action_with_video_cache, fullgraph=True)
    model.mot.prefill_video_cache_tensor = torch.compile(model.mot.prefill_video_cache_tensor, fullgraph=True)


def draw_noise(seed: int, shape: tuple[int, ...]) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn((1, *shape), generator=generator, device="cpu", dtype=torch.float32)


def _context_with_proprio(model, context, context_mask, proprio):
    device, dtype = model.device, model.torch_dtype
    return model._append_proprio_to_context(
        context=context.to(device, dtype), context_mask=context_mask.to(device), proprio=proprio.to(device, dtype)
    )


def video_attention_mask(model, device):

    tokens_per_frame = (VIDEO_LATENT[2] // 2) * (VIDEO_LATENT[3] // 2)
    return model.video_expert.build_video_to_video_mask(
        video_seq_len=VIDEO_LATENT[1] * tokens_per_frame, video_tokens_per_frame=tokens_per_frame, device=device
    )


@torch.no_grad()
def imagine(model, image, context, context_mask, video_seeds, steps: int = NUM_STEPS) -> torch.Tensor:

    device, dtype = model.device, model.torch_dtype
    batch = len(video_seeds)
    video = torch.cat([draw_noise(s, VIDEO_LATENT) for s in video_seeds]).to(device, dtype)
    first_frame = model.vae.model.encode(image.to(device, dtype).unsqueeze(2), model.vae.scale)
    video[:, :, 0:1] = first_frame
    video_mask = video_attention_mask(model, device)
    timesteps, deltas = model.infer_video_scheduler.build_inference_schedule(
        num_inference_steps=steps, device=device, dtype=dtype, shift_override=SIGMA_SHIFT
    )
    for t, delta in zip(timesteps, deltas):
        pred = model._denoise_video(
            latents_video=video,
            timestep_video=t.repeat(batch),
            context=context,
            context_mask=context_mask,
            video_self_attn_mask=video_mask,
            fuse_vae_embedding_in_latents=True,
        )
        video = model.infer_video_scheduler.step(pred, delta, video)
        video[:, :, 0:1] = first_frame
    return video


def readout(model, video, context, context_mask):

    device, dtype = model.device, model.torch_dtype
    batch = video.shape[0]
    with lora.frozen(model):
        (tokens, _, t_mod, video_context, video_context_mask, freqs, _, _, _, tokens_per_frame) = (
            model.video_expert.prepare(
                x=video,
                timestep=torch.zeros((batch,), dtype=dtype, device=device),
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=True,
            )
        )
        seq_len = int(tokens.shape[1])
        mask = model._build_mot_attention_mask(
            video_seq_len=seq_len,
            action_seq_len=ACTION_HORIZON,
            video_tokens_per_frame=tokens_per_frame,
            device=device,
        )
        cache_k, cache_v = model.mot.prefill_video_cache_tensor(
            video_tokens=tokens,
            video_freqs=freqs,
            video_t_mod=t_mod,
            video_context=video_context,
            video_context_mask=video_context_mask,
            video_attention_mask=mask[:seq_len, :seq_len],
        )
    return [k.clone() for k in cache_k], [v.clone() for v in cache_v], mask[seq_len:, :]


@torch.no_grad()
def decode_actions(model, video, context, context_mask, action_seeds, steps: int = NUM_STEPS) -> torch.Tensor:

    device, dtype = model.device, model.torch_dtype
    batch = video.shape[0]
    action = torch.cat([draw_noise(s, (ACTION_HORIZON, ACTION_DIM)) for s in action_seeds]).to(device, dtype)
    cache_k, cache_v, action_mask = readout(model, video, context, context_mask)
    timesteps, deltas = model.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=steps, device=device, dtype=dtype, shift_override=SIGMA_SHIFT
    )
    for t, delta in zip(timesteps, deltas):
        pred = model._denoise_action_with_video_cache(
            latents_action=action,
            timestep_action=t.repeat(batch),
            context=context,
            context_mask=context_mask,
            video_cache_k=cache_k,
            video_cache_v=cache_v,
            action_attention_mask=action_mask,
        )
        action = model.infer_action_scheduler.step(pred, delta, action)
    return action.float()


@torch.no_grad()
def infer_batch(
    model,
    image: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    proprio: torch.Tensor,
    video_seeds: list[int],
    action_seeds: list[int],
    steps: int = NUM_STEPS,
) -> tuple[torch.Tensor, torch.Tensor]:

    context, context_mask = _context_with_proprio(model, context, context_mask, proprio)
    video = imagine(model, image, context, context_mask, video_seeds, steps)
    return decode_actions(model, video, context, context_mask, action_seeds, steps).cpu(), video



def load(device: str = "cuda"):
    return load_model(load_cfg(), device)


def codec() -> Codec:
    return Codec(load_processor(load_cfg()))


def encode_instructions(instructions: list[str]) -> dict:

    model = load_model(load_cfg(), load_text_encoder=True)
    out = {}
    for instruction in instructions:
        context, mask = model.encode_prompt(PROMPT.format(task=instruction))
        out[instruction] = (context[0].to("cpu", torch.bfloat16), mask[0].to("cpu"))
    return out


def _images(model, requests) -> torch.Tensor:
    images = torch.from_numpy(np.stack([r["window"][-1] for r in requests])).permute(0, 3, 1, 2)
    assert tuple(images.shape[2:]) == IMAGE_HW
    return images.to(model.device, model.torch_dtype) * (2.0 / 255.0) - 1.0


def _texts(requests, contexts):
    return (torch.stack([contexts[r["instruction"]][0] for r in requests]),
            torch.stack([contexts[r["instruction"]][1] for r in requests]))


def serve(model, requests, contexts, steps: int = NUM_STEPS) -> list:

    context, context_mask = _texts(requests, contexts)
    proprio = torch.from_numpy(np.stack([r["proprio"] for r in requests]))
    action, video = infer_batch(model, _images(model, requests), context, context_mask, proprio,
                                [r["video_seed"] for r in requests], [r["action_seed"] for r in requests], steps)
    latents = video.cpu().view(torch.int16).numpy() if any(r["record"] for r in requests) else None
    return [(action[i].numpy(), latents[i] if r["record"] else None, None) for i, r in enumerate(requests)]



def build_inputs(model, batch) -> dict:

    latents = batch["video_latents"].to(model.device, model.torch_dtype, non_blocking=True)
    context = batch["context"].to(model.device, model.torch_dtype, non_blocking=True)
    mask = batch["context_mask"].to(model.device, torch.bool, non_blocking=True)
    proprio = batch["proprio"][:, 0].to(model.device, model.torch_dtype)
    context, mask = model._append_proprio_to_context(context=context, context_mask=mask, proprio=proprio)
    return {"input_latents": latents, "context": context, "context_mask": mask}


def world_loss(model, inputs) -> torch.Tensor:

    future = inputs["input_latents"]
    batch = future.shape[0]
    scheduler = model.train_video_scheduler
    noise = torch.randn_like(future)
    t = scheduler.sample_training_t(batch_size=batch, device=model.device, dtype=future.dtype)
    weight = scheduler.training_weight(t)
    noisy = scheduler.add_noise(future, noise, t)
    noisy[:, :, 0:1] = future[:, :, 0:1]
    pred = model._denoise_video(
        latents_video=noisy,
        timestep_video=t,
        context=inputs["context"],
        context_mask=inputs["context_mask"],
        video_self_attn_mask=video_attention_mask(model, model.device),
        fuse_vae_embedding_in_latents=True,
    )
    target = scheduler.training_target(future, noise, t)
    per_sample = F.mse_loss(pred[:, :, 1:].float(), target[:, :, 1:].float(), reduction="none").mean(dim=(1, 2, 3, 4))
    return per_sample * weight.to(per_sample)

