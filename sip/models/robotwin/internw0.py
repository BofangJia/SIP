from __future__ import annotations

import contextlib
import fcntl
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

from sip.method import lora
from sip.paths import BASELINE_WEIGHTS, CACHE, BASELINE_CODE
from sip.models.libero.fastwam import draw_noise
from sip.envs.robotwin import COLLECT_CLEAN

CODE = BASELINE_CODE / "InternW0"
RELEASE = BASELINE_WEIGHTS / "InternW0-RoboTwin-clean"
CKPT = RELEASE / "InternW0-RoboTwin-clean.pt"
DINO = BASELINE_WEIGHTS / "dinov3-vitb16-pretrain-lvd1689m"
TEXT_CACHE = CACHE / "text_embeds_internw0_robotwin.pt"

COLLECT = COLLECT_CLEAN
BENCH = "robotwin"
NUM_STEPS = 10
REPLAN = 16
CHUNKS_PER_PLAN = 4
HISTORY = (1, 1)
ACTION_TYPE = "qpos"
NOISE_SEED = 42
CAMERAS = ("head_camera", "left_camera", "right_camera")
CAMERA_HW = (240, 320)
IMAGE_HW = (384, 320)
ACTION_HORIZON, ACTION_DIM = 64, 37
RECORD = (48, 4, 24, 20)
COMPONENTS = ("mot", "proprio_encoder", "action_obs_visual_proj", "chunk_obs_query_encoder")


def _release() -> None:
    src = CODE / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    import w0

    found = Path(w0.__file__).resolve().parent.parent
    assert found == src.resolve(), f"w0 imports from {found}, not from the release code {src}"



def model_image(obs: dict) -> np.ndarray:

    cameras = [obs["observation"][name]["rgb"] for name in CAMERAS]
    assert all(c.shape == (*CAMERA_HW, 3) and c.dtype == np.uint8 for c in cameras), [c.shape for c in cameras]
    return np.concatenate(cameras, axis=1)


def proprio(obs: dict) -> np.ndarray:
    return np.asarray(obs["joint_action"]["vector"], dtype=np.float32)


class Codec:


    def __init__(self):
        _release()
        from w0.datasets.robotwin_posttrain import RobotwinPosttrainProcessor

        self.processor = RobotwinPosttrainProcessor(str(RELEASE / "normalization.json")).eval()

    def normalize_proprio(self, state: np.ndarray) -> np.ndarray:
        return self.processor.pack(torch.as_tensor(state).float().unsqueeze(0), "proprio")[0][0].numpy()

    def model_to_env(self, action: np.ndarray) -> np.ndarray:
        return self.processor.unpack_action(torch.as_tensor(action, dtype=torch.float32)).numpy()

    def env_to_model(self, env_action: np.ndarray) -> np.ndarray:
        return self.processor.pack(torch.as_tensor(env_action, dtype=torch.float32), "action")[0].numpy()


def codec() -> Codec:
    return Codec()



def _config() -> dict:

    from omegaconf import OmegaConf

    cfg = OmegaConf.to_container(OmegaConf.load(RELEASE / "source_evaluation_config.yaml").model, resolve=True)
    assert cfg.pop("_target_") == "w0.runtime.create_w0", cfg
    assert cfg["redirect_common_files"] and cfg["dino_config"]["model_name"] == "dinov3-vitb16-hf", cfg
    cfg["dino_config"]["weights_path"] = str(DINO)
    return cfg


def _load_dino(path: Path) -> tuple:

    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    config = DINOv3ViTConfig.from_dict(json.loads((path / "config.json").read_text()))
    found = (config.hidden_size, config.num_hidden_layers, config.num_attention_heads, config.patch_size, config.num_channels)
    assert found == (768, 12, 12, 16, 3), f"not DINOv3 ViT-B/16: {found}"
    with torch.random.fork_rng(devices=[]):
        backbone, info = DINOv3ViTModel.from_pretrained(
            str(path), config=config, local_files_only=True, use_safetensors=True, dtype=torch.float32,
            attn_implementation="sdpa", output_loading_info=True)
    errors = {key: info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(key)}
    assert not errors, f"Incomplete or incompatible DINOv3 B/16 checkpoint: {errors}"
    return backbone, None


def _behavior_gate(model, payload, path, **_) -> bool:

    from w0.models.wan22.helpers.checkpoint_behavior import model_behavior

    def contract(behavior: dict) -> dict:
        return {**behavior, "architecture": behavior["architecture"].replace("ahawam_", "w0_", 1),
                "dino_encoder": {k: v for k, v in behavior["dino_encoder"].items() if k != "weights_sha256"}}

    saved, built = contract(payload["behavior_config"]), contract(model_behavior(model))
    differing = {key: (saved.get(key), value) for key, value in built.items() if saved.get(key) != value}
    assert not differing, f"{path}: checkpoint behavior differs from the built model: {differing}"
    return False


@contextlib.contextmanager
def _one_at_a_time():

    with open(f"/dev/shm/internw0_load_{os.getuid()}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def load(device: str = "cuda"):

    _release()
    from w0.models.wan22 import dino_encoder
    from w0.runtime import create_w0

    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    dino_encoder._load_hf_b16 = _load_dino
    with _one_at_a_time():
        model = create_w0(**_config(), model_dtype=torch.bfloat16, device=str(device))
        model.validate_checkpoint_behavior = types.MethodType(_behavior_gate, model)
        payload = model.load_checkpoint(str(CKPT))
        for name in COMPONENTS:
            saved, built = payload[name], getattr(model, name).state_dict()
            assert saved.keys() == built.keys() and all(saved[k].shape == v.shape for k, v in built.items()), name
        released = json.loads((RELEASE / "normalization.json").read_text())
        for key in ("recipe", "action", "proprio"):
            assert payload["posttrain_statistics"][key] == released[key], key
        del payload
        model = model.to(device).eval()
    assert model.video_plan_steps == NUM_STEPS and model.action_chunk_size == REPLAN and model.action_horizon == ACTION_HORIZON
    assert model._future_video_layout() == (13, RECORD[1]) and model.uses_future_video() and model.observation_encoder == "dino"
    model.wam = "internw0"
    model.world_blocks = list(model.video_expert.blocks)
    model.lora_targets = lora.TARGETS
    model.plans = {}
    return model


def compile_cores(model) -> None:
    pass


def encode_instructions(instructions: list[str]) -> dict:

    _release()
    from types import SimpleNamespace

    from w0.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
    from w0.models.wan22.base_wam import BaseWAM
    from w0.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
    from w0.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

    cfg = _config()
    device = torch.device("cuda", torch.cuda.current_device())
    _, text_config, _, tokenizer_config = _resolve_configs(cfg["model_id"], cfg["tokenizer_model_id"], cfg["redirect_common_files"])
    text_config.download_if_necessary()
    tokenizer_config.download_if_necessary()
    holder = SimpleNamespace(
        device=device, tokenizer=HuggingfaceTokenizer(name=tokenizer_config.path, seq_len=cfg["tokenizer_max_len"], clean="whitespace"),
        text_encoder=_load_registered_model(text_config.path, "wan_video_text_encoder", torch_dtype=torch.bfloat16, device=str(device)).eval())
    out = {}
    for instruction in instructions:
        context, mask = BaseWAM.encode_prompt(holder, DEFAULT_PROMPT.format(task=instruction))
        assert context.shape == (1, cfg["tokenizer_max_len"], 4096) and bool(mask.all()), (context.shape, mask.sum())
        out[instruction] = (context[0].to("cpu"), mask[0].to("cpu"))
    return out


def _canvas(frame: np.ndarray) -> torch.Tensor:

    from w0.datasets.robotwin_posttrain import camera_canvas

    return camera_canvas([torch.as_tensor(part).permute(2, 0, 1).unsqueeze(0) for part in np.split(frame, len(CAMERAS), axis=1)])


def _proprio_rows(requests) -> torch.Tensor:
    return torch.from_numpy(np.stack([r["proprio"] for r in requests]))


@torch.no_grad()
def prepare(model, requests, contexts) -> dict:

    image = torch.cat([_canvas(r["window"][-1]) for r in requests]).to(model.device)
    texts = [contexts[r["instruction"]][:2] for r in requests]
    return {"image": image, "proprio": _proprio_rows(requests),
            "first": model._encode_input_image_latents_tensor(input_image=image, tiled=False),
            "context": torch.stack([c for c, _ in texts]).to(device=model.device, dtype=model.torch_dtype),
            "context_mask": torch.stack([m for _, m in texts]).to(device=model.device, dtype=torch.bool)}


def _schedule(model) -> tuple:
    return model.infer_video_scheduler.build_inference_schedule(num_inference_steps=model.video_plan_steps,
                                                                device=model.device, dtype=model.torch_dtype)


def _forward(model, latents: torch.Tensor, timestep: torch.Tensor, context: torch.Tensor, mask: torch.Tensor) -> tuple:

    expert = model.video_expert
    pre = expert.pre_dit(x=latents, timestep=timestep, context=context, context_mask=mask, action=None,
                         fuse_vae_embedding_in_latents=True, clean_prefix_frames=1, temporal_position_ids=None)
    attention = expert.build_video_to_video_mask(video_seq_len=pre["tokens"].shape[1],
                                                 video_tokens_per_frame=pre["meta"]["tokens_per_frame"], device=latents.device)
    return model.mot.forward_video_plan(video_pre=pre, video_attention_mask=attention, prefix_cache=None)


@torch.no_grad()
def _denoise(model, obs: dict, video_seeds) -> tuple:

    device, dtype, first = model.device, model.torch_dtype, obs["first"]
    latents = torch.cat([draw_noise(s, RECORD) for s in video_seeds]).to(device=device, dtype=dtype)
    latents[:, :, :1] = first
    read = None
    for timestep, delta in zip(*_schedule(model)):
        read = latents
        velocity, _ = _forward(model, latents, timestep.expand(latents.shape[0]), obs["context"], obs["context_mask"])
        latents = model.infer_video_scheduler.step(velocity, delta, latents)
        latents[:, :, :1] = first
    return read, latents


def generate(model, obs: dict, video_seeds) -> torch.Tensor:

    return _denoise(model, obs, video_seeds)[0]


@torch.no_grad()
def _plan_state(model, obs: dict, future: torch.Tensor, action_seeds) -> dict:

    device, dtype, batch = model.device, model.torch_dtype, future.shape[0]
    with lora.frozen(model):
        _, cache = _forward(model, future.to(device, dtype), _schedule(model)[0][-1].expand(batch), obs["context"], obs["context_mask"])
    noise = torch.cat([draw_noise(s, (ACTION_HORIZON, ACTION_DIM)) for s in action_seeds]).to(device=device, dtype=dtype)
    return {"batch_size": batch, "action_position_offset": 0, "video_plan_horizon": model.video_plan_horizon,
            "domain_id": model.action_expert.normalize_domain_id(0, batch_size=batch, device=device, allow_default=True),
            "start_latents": noise, "action_start_noise": noise.clone(),
            "context": obs["context"], "context_mask": obs["context_mask"],
            "video_kv_cache": cache, "video_seq_len": int(cache[0]["k"].shape[1]),
            "video_tokens_per_frame": int(cache[0]["k"].shape[1]) // RECORD[1],
            "action_history_kv_cache": None, "action_history_seq_len": 0}


@torch.no_grad()
def _chunk(model, state: dict, image: torch.Tensor, proprio_rows: torch.Tensor, index: int) -> torch.Tensor:

    result = model.infer_action_chunk(inference_state=state, chunk_obs_image=image, chunk_proprio=proprio_rows,
                                      chunk_index=index, num_inference_steps=NUM_STEPS, sigma_shift=None, tiled=False)
    return result["final_latents_chunk"].to(device="cpu", dtype=torch.float32)


def act(model, obs: dict, future: torch.Tensor, action_seeds) -> torch.Tensor:

    return _chunk(model, _plan_state(model, obs, future, action_seeds), obs["image"], obs["proprio"], 0)


@torch.no_grad()
def serve(model, requests, contexts, steps: int = NUM_STEPS) -> list:

    assert steps == NUM_STEPS, f"InternW0 serves its release steps {NUM_STEPS}, not {steps}"
    replies = []
    for request in requests:
        index, record = request["memory"], None
        if index is None or index == CHUNKS_PER_PLAN:
            index = 0
            obs = prepare(model, [request], contexts)
            future, plan = _denoise(model, obs, [request["video_seed"]])
            model.plans[request["worker"]] = _plan_state(model, obs, future, [request["action_seed"]])
            if request["record"]:
                record = plan[0].cpu().view(torch.int16).numpy()
        image = _canvas(request["window"][-1]).to(model.device)
        chunk = _chunk(model, model.plans[request["worker"]], image, _proprio_rows([request]), index)
        replies.append((chunk[0].numpy(), record, index + 1))
    return replies



def build_inputs(model, batch) -> dict:

    device, dtype = model.device, model.torch_dtype
    latents = batch["video_latents"].to(device, dtype, non_blocking=True)
    assert tuple(latents.shape[1:]) == RECORD, (tuple(latents.shape), RECORD)
    return {"latents": latents, "context": batch["context"].to(device, dtype, non_blocking=True),
            "context_mask": batch["context_mask"].to(device, torch.bool, non_blocking=True)}


def world_loss(model, inputs: dict) -> torch.Tensor:

    import torch.nn.functional as F

    x = inputs["latents"]
    scheduler = model.train_video_scheduler
    timestep = scheduler.sample_training_t(batch_size=x.shape[0], device=x.device, dtype=x.dtype)
    noise = torch.randn_like(x)
    noisy = scheduler.add_noise(x, noise, timestep)
    target = scheduler.training_target(x, noise, timestep)
    noisy[:, :, 0:1] = x[:, :, 0:1]
    velocity, _ = _forward(model, noisy, timestep, inputs["context"], inputs["context_mask"])
    per_frame = F.mse_loss(velocity[:, :, 1:].float(), target[:, :, 1:].float(), reduction="none").mean(dim=(1, 3, 4))
    return per_frame.mean(dim=1) * scheduler.training_weight(timestep)
