from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from sip.method import lora
from sip.models.codec import Codec
from sip.models.libero.fastwam import PROMPT, draw_noise
from sip.paths import BASELINE_CODE, BASELINE_WEIGHTS, CACHE

CODE = BASELINE_CODE / "LongLive/Long-WAM/src"
RELEASE = BASELINE_WEIGHTS / "Long-WAM-RoboTwin2.0-IDM"
TEXT_CACHE = CACHE / "text_embeds_longwam_robotwin.pt"

BENCH = "robotwin"
ACTION_TYPE = "qpos"
NOISE_SEED = 0
NUM_STEPS = 10
VIDEO_STEPS = 4
COMPLETION_STEPS = 10
REPLAN = 24
HISTORY = (13, 4)
ACTION_HORIZON = 32
ACTION_DIM = 14
CLEAN_FRAMES = 4
IMAGE_HW = (384, 320)
CAMERA_HW = (240, 320)
LAYOUT = {"head_camera": (256, 320), "left_camera": (128, 160), "right_camera": (128, 160)}
HISTORY_LATENT = (48, CLEAN_FRAMES, 24, 20)
FUTURE_LATENT = (48, 2, 24, 20)
RECORD = (48, CLEAN_FRAMES + 2, 24, 20)


def _import_release() -> None:
    assert os.environ.get("DIFFSYNTH_SKIP_DOWNLOAD") == "true", "source env.sh first: DIFFSYNTH_SKIP_DOWNLOAD"
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))


def _run_config():

    _import_release()
    from longwam.inference import load_run_config

    return load_run_config(RELEASE / "config.yaml")


def _build(device: str, load_text_encoder: bool):

    _import_release()
    from hydra.utils import instantiate
    from longwam.inference import model_config_for_inference

    model_cfg = model_config_for_inference(_run_config(), load_text_encoder=load_text_encoder)
    model_cfg.redirect_common_files = True
    return instantiate(model_cfg, model_dtype=torch.bfloat16, device=device)


def _texts(model, requests, contexts):
    context = torch.stack([contexts[r["instruction"]][0] for r in requests]).to(model.device, model.torch_dtype)
    mask = torch.stack([contexts[r["instruction"]][1] for r in requests]).to(model.device, torch.bool)
    return context, mask


def _frame(model, image: np.ndarray) -> torch.Tensor:

    assert image.shape == (*IMAGE_HW, 3) and image.dtype == np.int16, (image.shape, image.dtype)
    x = torch.from_numpy(np.ascontiguousarray(image)).to(model.device).view(torch.bfloat16).permute(2, 0, 1)
    return x.mul(2.0).sub(1.0)


def _encode_history(model, window: np.ndarray) -> torch.Tensor:

    assert window.shape[0] == HISTORY[0], (window.shape, HISTORY)
    video = torch.stack([_frame(model, image) for image in window], dim=1).unsqueeze(0)
    latents = model._encode_video_latents(video)
    assert tuple(latents.shape[1:]) == HISTORY_LATENT, (tuple(latents.shape), HISTORY_LATENT)
    return latents


def _denoise(model, obs: dict, future: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:

    ntt = float(model.train_video_scheduler.num_train_timesteps)
    history = obs["history"]
    for i in range(len(sigmas) - 1):
        delta = (sigmas[i + 1] - sigmas[i]).to(dtype=future.dtype)
        timestep = (sigmas[i] * ntt).reshape(1).to(dtype=history.dtype, device=model.device)
        pred = model._predict_video_noise(
            latents_video=torch.cat([history, future], dim=2),
            timestep_video=timestep,
            context=obs["context"],
            context_mask=obs["context_mask"],
            fuse_vae_embedding_in_latents=True,
            num_clean_frames=CLEAN_FRAMES,
        )
        future = model.infer_video_scheduler.step(pred[:, :, CLEAN_FRAMES:], delta, future)
    return future


def _imagination_sigmas(model) -> torch.Tensor:

    sigma_target = float(model.imagine_timestep) / float(model.train_video_scheduler.num_train_timesteps)
    u = torch.linspace(1.0, 0.0, VIDEO_STEPS + 1, device=model.device, dtype=torch.float32)
    full = model.infer_video_scheduler._phi(u, model.infer_video_scheduler.shift)
    return sigma_target + (full - full[-1]) * ((1.0 - sigma_target) / (full[0] - full[-1] + 1e-12))


def _completion_sigmas(model) -> torch.Tensor:

    sigma_target = float(model.imagine_timestep) / float(model.train_video_scheduler.num_train_timesteps)
    u = torch.linspace(1.0, 0.0, COMPLETION_STEPS + 1, device=model.device, dtype=torch.float32)
    full = model.infer_video_scheduler._phi(u, model.infer_video_scheduler.shift)
    return torch.cat([torch.full((1,), sigma_target, device=model.device, dtype=torch.float32),
                      full[full < sigma_target]])


@torch.no_grad()
def complete(model, obs: dict, future: torch.Tensor) -> torch.Tensor:

    return _denoise(model, obs, future.to(model.device, model.torch_dtype), _completion_sigmas(model))



def _camera(image: np.ndarray, layout_hw: tuple[int, int]) -> torch.Tensor:

    import torchvision.transforms.functional as F
    from torchvision.transforms import InterpolationMode

    assert image.shape == (*CAMERA_HW, 3) and image.dtype == np.uint8, (image.shape, image.dtype)
    x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
    x = F.resize(x, size=list(CAMERA_HW), interpolation=InterpolationMode.BILINEAR, antialias=True)
    return F.resize(x, size=list(layout_hw), interpolation=InterpolationMode.BILINEAR, antialias=True)


def model_image(obs: dict) -> np.ndarray:

    cams = obs["observation"]
    head, left, right = (_camera(cams[name]["rgb"], LAYOUT[name]) for name in LAYOUT)
    frame = torch.cat([head, torch.cat([left, right], dim=2)], dim=1).to(torch.bfloat16)
    return frame.permute(1, 2, 0).contiguous().view(torch.int16).numpy()


def proprio(obs: dict) -> np.ndarray:

    return np.asarray(obs["joint_action"]["vector"], dtype=np.float32)



def load(device: str = "cuda"):

    cfg = _run_config()
    train = cfg.data.train
    found = ([m["key"] for m in train.shape_meta["images"]], [list(m["shape"]) for m in train.shape_meta["images"]],
             list(train.video_size), train.concat_multi_camera, int(train.past_obs_size),
             int(train.action_video_freq_ratio), int(train.action_chunk), int(train.num_frames),
             train.processor.norm_default_mode, bool(train.processor.use_stepwise_action_norm), int(cfg.model.proprio_dim),
             int(cfg.model.action_dit_config.action_dim), bool(cfg.model.video_dit_config.action_conditioned))
    expected = (["cam_high", "cam_left_wrist", "cam_right_wrist"], [[3, *CAMERA_HW]] * 3, list(IMAGE_HW), "robotwin",
                48, HISTORY[1], ACTION_HORIZON, 81, "z-score", False, ACTION_DIM, ACTION_DIM, False)
    assert found == expected, (found, expected)
    model = _build(device, load_text_encoder=False)
    payload = torch.load(RELEASE / "model.pt", map_location="cpu", mmap=True, weights_only=True)
    assert {"mot", "proprio_encoder"} <= set(payload), f"{RELEASE / 'model.pt'} holds {sorted(payload)}"
    model.mot.load_state_dict(payload["mot"], strict=True)
    model.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
    del payload
    found = (int(model.num_clean_frames), int(model.num_imagine_frames), float(model.imagine_timestep),
             int(model.imagine_infer_steps), bool(model.joint_denoise), model.video_expert.video_attention_mask_mode)
    assert found == (CLEAN_FRAMES, FUTURE_LATENT[1], 900.0, VIDEO_STEPS, False, "per_frame_causal"), found
    model.wam = "longwam"
    model.world_blocks = list(model.video_expert.blocks)
    model.lora_targets = lora.TARGETS
    return model.to(device).eval()


def compile_cores(model) -> None:
    pass


def _processor():

    _import_release()
    from hydra.utils import instantiate
    from longwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

    processor = instantiate(_run_config().data.train.processor, train_transforms=None).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(RELEASE / "dataset_stats.json")))
    return processor


def codec() -> Codec:

    return Codec(_processor(), gripper=False)


def encode_instructions(instructions: list[str]) -> dict:

    from types import SimpleNamespace

    _import_release()
    from longwam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
    from longwam.models.wan22.longwam_base import LongWAMBase
    from longwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

    cfg = _run_config().model
    _, text_config, _, tokenizer_config = _resolve_configs(cfg.model_id, cfg.tokenizer_model_id,
                                                           redirect_common_files=True)
    text_config.download_if_necessary()
    tokenizer_config.download_if_necessary()
    holder = SimpleNamespace(
        device=torch.device("cuda"),
        text_encoder=_load_registered_model(text_config.path, "wan_video_text_encoder", torch.bfloat16, "cuda").eval(),
        tokenizer=HuggingfaceTokenizer(name=tokenizer_config.path, seq_len=int(cfg.tokenizer_max_len), clean="whitespace"),
    )
    out = {}
    for instruction in instructions:
        context, mask = LongWAMBase.encode_prompt(holder, PROMPT.format(task=instruction))
        out[instruction] = (context[0].to("cpu", torch.bfloat16), mask[0].to("cpu"))
    return out


@torch.no_grad()
def prepare(model, requests, contexts) -> dict:

    history = torch.cat([_encode_history(model, r["window"]) for r in requests])
    context, mask = _texts(model, requests, contexts)
    proprio = torch.from_numpy(np.stack([r["proprio"] for r in requests])).to(model.device, model.torch_dtype)
    context, mask = model._append_proprio_to_context(context=context, context_mask=mask, proprio=proprio)
    return {"history": history, "context": context, "context_mask": mask}


def initial_noise(video_seeds, shape: tuple = FUTURE_LATENT) -> torch.Tensor:

    return torch.cat([draw_noise(s, shape) for s in video_seeds])


@torch.no_grad()
def generate(model, obs: dict, video_seeds) -> torch.Tensor:

    future = initial_noise(video_seeds, FUTURE_LATENT).to(device=model.device, dtype=model.torch_dtype)
    return _denoise(model, obs, future, _imagination_sigmas(model))


@torch.no_grad()
def act(model, obs: dict, future: torch.Tensor, action_seeds) -> torch.Tensor:

    device, dtype = model.device, model.torch_dtype
    video = torch.cat([obs["history"], future.to(device, dtype)], dim=2)
    batch = video.shape[0]
    action = torch.cat([draw_noise(s, (ACTION_HORIZON, ACTION_DIM)) for s in action_seeds]).to(device, dtype)
    with lora.frozen(model):
        pre = model.video_expert.pre_dit(
            x=video,
            timestep=torch.full((batch,), float(model.imagine_timestep), dtype=dtype, device=device),
            context=obs["context"],
            context_mask=obs["context_mask"],
            action=None,
            fuse_vae_embedding_in_latents=True,
            num_clean_frames=CLEAN_FRAMES,
        )
        seq = int(pre["tokens"].shape[1])
        mask = model._build_mot_attention_mask(
            video_seq_len=seq,
            action_seq_len=ACTION_HORIZON,
            video_tokens_per_frame=int(pre["meta"]["tokens_per_frame"]),
            device=device,
            num_imagine_frames=FUTURE_LATENT[1],
        )
        cache = model.mot.prefill_video_cache(
            video_tokens=pre["tokens"],
            video_freqs=pre["freqs"],
            video_t_mod=pre["t_mod"],
            video_context_payload={"context": pre["context"], "mask": pre["context_mask"]},
            video_attention_mask=mask[:seq, :seq],
        )
    timesteps, deltas = model.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=NUM_STEPS, device=device, dtype=dtype
    )
    for t, delta in zip(timesteps, deltas):
        pred = model._predict_action_noise_with_cache(
            latents_action=action,
            timestep_action=t.unsqueeze(0).to(dtype=dtype, device=device),
            context=obs["context"],
            context_mask=obs["context_mask"],
            video_kv_cache=cache,
            attention_mask=mask,
            video_seq_len=seq,
        )
        action = model.infer_action_scheduler.step(pred, delta, action)
    return action.float().cpu()


def serve(model, requests, contexts, steps: int = NUM_STEPS) -> list:

    assert steps == NUM_STEPS, f"Long-WAM serves its release steps {NUM_STEPS}, not {steps}"
    obs = prepare(model, requests, contexts)
    future = generate(model, obs, [r["video_seed"] for r in requests])
    chunks = act(model, obs, future, [r["action_seed"] for r in requests])
    records = {}
    recording = [i for i, r in enumerate(requests) if r["record"]]
    if recording:
        sub = {key: value[recording] for key, value in obs.items()}
        clean = torch.cat([sub["history"], complete(model, sub, future[recording])], dim=2)
        records = dict(zip(recording, clean.cpu().view(torch.int16).numpy()))
    return [(chunks[i].numpy(), records.get(i), None) for i in range(len(requests))]



def build_inputs(model, batch) -> dict:

    latents = batch["video_latents"].to(model.device, model.torch_dtype, non_blocking=True)
    assert tuple(latents.shape[1:]) == RECORD, (tuple(latents.shape), RECORD)
    context = batch["context"].to(model.device, model.torch_dtype, non_blocking=True)
    mask = batch["context_mask"].to(model.device, torch.bool, non_blocking=True)
    proprio = batch["proprio"][:, 0].to(model.device, model.torch_dtype, non_blocking=True)
    context, mask = model._append_proprio_to_context(context=context, context_mask=mask, proprio=proprio)
    return {"input_latents": latents, "context": context, "context_mask": mask}


def world_loss(model, inputs) -> torch.Tensor:

    clean = inputs["input_latents"]
    scheduler = model.train_video_scheduler
    noise = torch.randn_like(clean)
    t = scheduler.sample_training_t(batch_size=clean.shape[0], device=model.device, dtype=clean.dtype)
    noisy = scheduler.add_noise(clean, noise, t)
    noisy[:, :, :CLEAN_FRAMES] = clean[:, :, :CLEAN_FRAMES]
    expert = model.video_expert
    pre = expert.pre_dit(x=noisy, timestep=t, context=inputs["context"], context_mask=inputs["context_mask"],
                         action=None, fuse_vae_embedding_in_latents=True, num_clean_frames=CLEAN_FRAMES)
    tokens = pre["tokens"]
    self_mask = expert.build_video_to_video_mask(video_seq_len=tokens.shape[1],
                                                 video_tokens_per_frame=int(pre["meta"]["tokens_per_frame"]),
                                                 device=tokens.device)
    for block in expert.blocks:
        tokens = block(tokens, pre["context"], pre["t_mod"], pre["freqs"], context_mask=pre["context_mask"],
                       self_attn_mask=self_mask)
    pred = expert.post_dit(tokens, pre)
    target = scheduler.training_target(clean, noise, t)
    per_sample = F.mse_loss(pred[:, :, CLEAN_FRAMES:].float(), target[:, :, CLEAN_FRAMES:].float(),
                            reduction="none").mean(dim=(1, 2, 3, 4))
    return per_sample * scheduler.training_weight(t).to(per_sample)
