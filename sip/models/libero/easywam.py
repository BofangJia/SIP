from __future__ import annotations

import contextlib
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

from sip.method import lora
from sip.envs.libero import model_image
from sip.models.codec import Codec
from sip.paths import BASELINE_CODE, BASELINE_WEIGHTS, CACHE

EASYWAM = BASELINE_CODE / "EasyWAM"
SRC = EASYWAM / "src"
WEIGHTS = BASELINE_WEIGHTS / "EasyWAM-MoT-IDM-Wan22"
CKPT = WEIGHTS / "libero_mot_idm_wan22.pt"
STATS = WEIGHTS / "libero_dataset_stats.json"
BASE = Path(os.environ["DIFFSYNTH_MODEL_BASE_PATH"])
VAE = BASE / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors"
T5 = BASE / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors"
TOKENIZER = BASE / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"
TASK = "libero_easywam_mot_idm_wan22"
TEXT_CACHE = CACHE / "text_embeds_easywam.pt"

BENCH = "libero"
NUM_STEPS = 10
SIGMA_SHIFT = 5.0
ACTION_HORIZON = 32
REPLAN = 10
HISTORY = (1, 1)
IMAGE_HW = (224, 448)
RECORD = (48, 3, 14, 28)


def _release() -> None:

    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    import model as release

    found = Path(release.__file__).resolve().parent.parent
    assert found == SRC.resolve(), f"the package `model` imports from {found}, not from the release code {SRC}"


def release_cfg():

    _release()
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(EASYWAM / "configs"), version_base="1.3"):
        return compose(config_name="benchmark/sim_libero",
                       overrides=[f"task={TASK}", "model.backbone.attention_backend=sdpa"])


def release_processor(cfg=None):

    _release()
    from data.lerobot.utils.normalizer import load_dataset_stats_from_json
    from hydra.utils import instantiate

    processor = instantiate((release_cfg() if cfg is None else cfg).data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(STATS)))
    return processor


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _strict(module: torch.nn.Module, state: dict, assign: bool = False) -> int:

    module.load_state_dict(state, strict=True, assign=assign)
    return len(state)


def load(device: str = "cuda"):

    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    cfg = release_cfg().model
    from model.backbone.wan22.wan_video_dit import WanVideoDiT
    from model.backbone.wan22.wan_video_vae import WanVideoVAE38, wan_video_vae_state_dict_converter
    from model.component.action_dit import ActionDiT, validate_policy_action_config
    from model.component.mot import MoT
    from model.easywam_mot_idm import EasyWAMMoTIDM
    from model.helpers.inference import configure_model_execution

    def container(node):
        return OmegaConf.to_container(node, resolve=True)

    with _default_dtype(torch.bfloat16):
        video = WanVideoDiT(**container(cfg.backbone.dit_config))
        action = ActionDiT(**container(cfg.action_dit_config))
    vae = WanVideoVAE38()
    loaded = {"vae": _strict(vae, wan_video_vae_state_dict_converter(load_file(str(VAE))))}
    video_scheduler, action_scheduler = container(cfg.video_scheduler), container(cfg.action_scheduler)
    model = EasyWAMMoTIDM(
        video_expert=video, action_expert=action, mot=MoT({"video": video, "action": action}), vae=vae,
        text_dim=int(cfg.backbone.text_dim), state_dim=int(cfg.state_dim), state_position=str(cfg.state_position),
        projector_hidden_dim=int(cfg.projector_hidden_dim), device=device, torch_dtype=torch.bfloat16,
        video_train_shift=float(video_scheduler["train_shift"]),
        video_infer_shift=float(video_scheduler["infer_shift"]),
        video_num_train_timesteps=int(video_scheduler["num_train_timesteps"]),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(cfg.loss.lambda_video), loss_lambda_action=float(cfg.loss.lambda_action),
        video_cond_noise_prob=float(cfg.video_cond_noise_prob),
    )
    payload = torch.load(CKPT, map_location="cpu", mmap=True, weights_only=True)
    assert payload.get("format") != "trainable_lora" and "mot" in payload, f"{CKPT} is not a full-parameter checkpoint"
    for key, expected in (("model_variant", model.model_variant), ("backbone_name", model.backbone_name),
                          ("state_position", model.state_position)):
        assert payload.get(key) == expected, f"{CKPT}: {key} {payload.get(key)!r}, the model is {expected!r}"
    validate_policy_action_config(model, payload)
    loaded["mot"] = _strict(model.mot, payload["mot"])
    loaded["state_encoder"] = _strict(model.state_encoder, payload["state_encoder"])
    del payload
    configure_model_execution(model, vae_micro_batch_size=None, inference_cross_kv_reuse=True)
    for scheduler in (model.infer_video_scheduler, model.infer_action_scheduler, model.train_video_scheduler):
        assert scheduler.shift == SIGMA_SHIFT, (scheduler.shift, SIGMA_SHIFT)
    assert model.video_expert.fuse_vae_embedding_in_latents and model.action_expert.action_dim == 7
    model.loaded = loaded
    model.wam = "easywam"
    model.world_blocks = list(model.video_expert.blocks)
    model.lora_targets = lora.TARGETS
    return model.eval()


def compile_cores(model) -> None:
    pass


def codec() -> Codec:
    return Codec(release_processor())


def text_encoder(device: str = "cuda"):

    _release()
    from model.backbone.wan22.wan_video_text_encoder import WanHuggingfaceTokenizer, WanTextEncoder
    from safetensors.torch import load_file

    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    with torch.device("meta"):
        encoder = WanTextEncoder()
    _strict(encoder, load_file(str(T5), device=str(target)), assign=True)
    length = int(release_cfg().model.backbone.tokenizer_max_len)
    tokenizer = WanHuggingfaceTokenizer(name=str(TOKENIZER), seq_len=length, clean="whitespace")
    return types.SimpleNamespace(text_encoder=encoder.to(target, torch.bfloat16).eval(), tokenizer=tokenizer,
                                 device=target)


def encode_instructions(instructions: list[str]) -> dict:

    text = text_encoder()
    from data.lerobot.prompts import DEFAULT_PROMPT
    from model.easywam_mot import EasyWAMMoT

    out = {}
    for instruction in instructions:
        context, mask = EasyWAMMoT.encode_prompt(text, DEFAULT_PROMPT.format(task=instruction))
        out[instruction] = (context[0].to("cpu", torch.bfloat16), mask[0].to("cpu"))
    return out


def noise(seeds, shape) -> torch.Tensor:

    from model.helpers.batching import randn_per_sample

    return randn_per_sample(tuple(shape), seeds=[int(s) for s in seeds], batch_size=len(seeds), rand_device="cpu")


def images(requests) -> torch.Tensor:

    rgb = torch.from_numpy(np.stack([r["window"][-1] for r in requests])).permute(0, 3, 1, 2)
    assert tuple(rgb.shape[2:]) == IMAGE_HW and rgb.dtype == torch.uint8, (tuple(rgb.shape), rgb.dtype)
    return rgb.to(dtype=torch.float32) * (2.0 / 255.0) - 1.0


@torch.no_grad()
def prepare(model, requests, contexts) -> dict:

    from model.component.attention import prepare_key_padding_mask

    device, dtype = model.device, model.torch_dtype
    image = images(requests).to(device=device, dtype=dtype)
    context = torch.stack([contexts[r["instruction"]][0] for r in requests]).to(device=device, dtype=dtype)
    mask = torch.stack([contexts[r["instruction"]][1] for r in requests]).to(device=device, dtype=torch.bool)
    proprio = torch.from_numpy(np.stack([r["proprio"] for r in requests])).to(device=device, dtype=dtype)
    return {
        "first_frame": model._encode_input_image_latents_tensor(input_image=image),
        "context": context,
        "context_mask": prepare_key_padding_mask(mask),
        "video_context": model.video_expert.project_context(context),
        "action_context": model.action_expert.project_context(context),
        "proprio": proprio,
    }


@torch.no_grad()
def generate(model, obs: dict, video_seeds) -> torch.Tensor:

    first = obs["first_frame"]
    batch, device = first.shape[0], model.device
    video = noise(video_seeds, RECORD).to(device=device, dtype=model.torch_dtype)
    video[:, :, 0:1] = first.clone()
    timesteps, deltas = model.infer_video_scheduler.build_inference_schedule(
        num_inference_steps=NUM_STEPS, device=device, dtype=video.dtype, shift_override=None)
    text_kv = model.video_expert.build_cross_attention_kv_cache(obs["video_context"])
    for t, delta in zip(timesteps, deltas):
        pred = model._predict_video_noise(
            latents_video=video,
            timestep_video=t.expand(batch).to(dtype=video.dtype, device=device),
            context=obs["context"],
            context_mask=obs["context_mask"],
            fuse_vae_embedding_in_latents=True,
            projected_context=obs["video_context"],
            cross_kv_cache=text_kv,
        )
        video = model.infer_video_scheduler.step(pred, delta, video)
        video[:, :, 0:1] = first.clone()
    return video[:, :, 1:]


@torch.no_grad()
def readout(model, obs: dict, future: torch.Tensor):

    video = torch.cat([obs["first_frame"], future], dim=2)
    batch, device = video.shape[0], model.device
    with lora.frozen(model):
        text_kv = model.video_expert.build_cross_attention_kv_cache(obs["video_context"])
        pre = model.video_expert.pre_dit(
            prepare_rotary_factors=False,
            x=video,
            timestep=torch.zeros((batch,), dtype=video.dtype, device=device),
            context=obs["video_context"],
            context_mask=obs["context_mask"],
            fuse_vae_embedding_in_latents=True,
            context_is_projected=True,
            cross_kv_cache=text_kv,
        )
        seq_len = int(pre["tokens"].shape[1])
        mask = model._build_mot_attention_mask(
            video_seq_len=seq_len,
            action_seq_len=ACTION_HORIZON + model._state_sequence_length(obs["proprio"]),
            video_tokens_per_frame=int(pre["meta"]["tokens_per_frame"]),
            device=pre["tokens"].device,
        )
        cache = model.mot.prefill_video_cache(
            video_tokens=pre["tokens"],
            video_freqs=pre["freqs"],
            video_t_mod=pre["t_mod"],
            video_context_payload={"context": pre["context"], "mask": pre["context_mask"],
                                   "kv_cache": pre["cross_kv_cache"]},
            video_attention_mask=mask.slice(0, seq_len, 0, seq_len),
        )
    return cache, mask, seq_len


@torch.no_grad()
def act(model, obs: dict, future: torch.Tensor, action_seeds) -> torch.Tensor:

    batch, device = future.shape[0], model.device
    action = noise(action_seeds, (ACTION_HORIZON, model.action_expert.action_dim)).to(device=device,
                                                                                      dtype=model.torch_dtype)
    cache, mask, seq_len = readout(model, obs, future)
    timesteps, deltas = model.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=NUM_STEPS, device=device, dtype=action.dtype, shift_override=None)
    action_kv = model.action_expert.build_cross_attention_kv_cache(obs["action_context"])
    for t, delta in zip(timesteps, deltas):
        pred = model._predict_action_noise_with_cache(
            latents_action=action,
            timestep_action=t.expand(batch).to(dtype=action.dtype, device=device),
            context=obs["context"],
            context_mask=obs["context_mask"],
            video_kv_cache=cache,
            attention_mask=mask,
            video_seq_len=seq_len,
            action_context=obs["action_context"],
            action_cross_kv_cache=action_kv,
            state=obs["proprio"],
        )
        action = model.infer_action_scheduler.step(pred, delta, action)
    return action.detach().to(device="cpu", dtype=torch.float32)


def serve(model, requests, contexts, steps: int = NUM_STEPS) -> list:

    assert steps == NUM_STEPS, f"EasyWAM-MoT-IDM serves the release's {NUM_STEPS} denoising steps, not {steps}"
    obs = prepare(model, requests, contexts)
    future = generate(model, obs, [r["video_seed"] for r in requests])
    chunks = act(model, obs, future, [r["action_seed"] for r in requests])
    records = None
    if any(r["record"] for r in requests):
        records = torch.cat([obs["first_frame"], future], dim=2).cpu().view(torch.int16).numpy()
    return [(chunks[i].numpy(), records[i] if r["record"] else None, None) for i, r in enumerate(requests)]



def build_inputs(model, batch) -> dict:

    from model.component.attention import elide_fully_valid_attention_mask

    device, dtype = model.device, model.torch_dtype
    latents = batch["video_latents"]
    assert tuple(latents.shape[1:]) == RECORD, (tuple(latents.shape), RECORD)
    context_mask = elide_fully_valid_attention_mask(batch["context_mask"])
    return {
        "input_latents": latents.to(device=device, dtype=dtype, non_blocking=True),
        "context": batch["context"].to(device=device, dtype=dtype, non_blocking=True),
        "context_mask": None if context_mask is None else context_mask.to(device=device, dtype=torch.bool),
        "image_is_pad": torch.zeros(latents.shape[0], 9, dtype=torch.bool, device=device),
    }


def world_loss(model, inputs) -> torch.Tensor:

    from model.component.attention import prepare_key_padding_mask
    from model.easywam_mot import EasyWAMMoT

    latents = inputs["input_latents"]
    scheduler = model.train_video_scheduler
    eps = torch.randn_like(latents)
    t = scheduler.sample_training_t(batch_size=latents.shape[0], device=model.device, dtype=latents.dtype)
    noisy = scheduler.add_noise(latents, eps, t)
    target = scheduler.training_target(latents, eps, t)
    noisy[:, :, 0:1] = latents[:, :, 0:1]
    pred = EasyWAMMoT._predict_video_noise.__wrapped__(
        model,
        latents_video=noisy,
        timestep_video=t,
        context=inputs["context"],
        context_mask=prepare_key_padding_mask(inputs["context_mask"]),
        fuse_vae_embedding_in_latents=True,
    )
    per_sample = model._compute_video_loss_per_sample(
        pred_video=pred[:, :, 1:], target_video=target[:, :, 1:], image_is_pad=inputs["image_is_pad"],
        include_initial_video_step=False,
    )
    return per_sample * scheduler.training_weight(t).to(per_sample.device, dtype=per_sample.dtype)
