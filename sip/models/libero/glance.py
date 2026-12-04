from __future__ import annotations

import contextlib
import json
import sys

import numpy as np
import torch

from sip.method import lora
from sip.models.codec import Codec
from sip.paths import BASELINE_WEIGHTS, CACHE, BASELINE_CODE

CODE = BASELINE_CODE / "GlanceWAM"
RUN = BASELINE_WEIGHTS / "GlanceWAM" / "checkpoints" / "glancewam_libero"
CKPT = RUN / "checkpoints" / "steps_15000_pytorch_model_ema.pt"
BASE = BASELINE_WEIGHTS / "SkyReels-V2-DF-1.3B-540P-Diffusers"
TEXT_CACHE = CACHE / "text_embeds_glance.pt"

BENCH = "libero"
NUM_STEPS = 10
REPLAN = 8
HISTORY = (1, 1)
ACTION_HORIZON = 8
GOAL_ROWS = 48
HOLD = GOAL_ROWS // REPLAN
IMAGE_HW = (224, 448)
LATENT = (16, 1, 28, 56)
RECORD = (16, 2, 28, 56)
TEXT_LEN = 512
TEXT_ROWS = 128
FLEX_KERNEL_OPTIONS = {"fwd_BLOCK_M": 128, "fwd_BLOCK_N": 64, "fwd_num_warps": 8, "fwd_num_stages": 2,
                       "bwd_BLOCK_M1": 64, "bwd_BLOCK_N1": 64, "bwd_BLOCK_M2": 64, "bwd_BLOCK_N2": 64,
                       "bwd_num_warps": 4, "bwd_num_stages": 2}
TARGETS = (
    "attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0",
    "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0",
    "ffn.net.0.proj", "ffn.net.2",
)


def _noise(seed: int, shape: tuple[int, ...]) -> torch.Tensor:

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn((1, *shape), generator=generator, device="cpu", dtype=torch.float32)



def _check_config(config: dict) -> None:

    framework, data = config["framework"], config["datasets"]["vla_data"]
    world = framework["world_model"]
    actual = {"name": framework["name"], "base_wm": world["base_wm"], "future_frame_idx": data["future_frame_idx"],
              "goal_frame_range": data["goal_frame_range"], "action_horizon": framework["action_model"]["action_horizon"],
              "goal_gen_steps": framework["goal_conditioning"]["goal_gen_steps"],
              "num_history_frames": world["num_history_frames"], "camera_concat": world["camera_concat"],
              "vae_input_size": world["vae_input_size"], "obs_image_size": framework["obs_image_size"],
              "text_max_length": world["text_max_length"]}
    expected = {"name": "GlanceWAM", "base_wm": "Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers",
                "future_frame_idx": GOAL_ROWS, "goal_frame_range": [1, GOAL_ROWS], "action_horizon": ACTION_HORIZON,
                "goal_gen_steps": NUM_STEPS, "num_history_frames": 1, "camera_concat": "side_by_side",
                "vae_input_size": list(IMAGE_HW), "obs_image_size": None, "text_max_length": TEXT_LEN}
    assert actual == expected, f"{RUN / 'config.yaml'}: {actual}, this backend transcribes {expected}"


@contextlib.contextmanager
def _dit_from_config():

    from diffusers import SkyReelsV2Transformer3DModel as DiT

    def build(path, subfolder, revision=None, torch_dtype=None):
        return DiT.from_config(DiT.load_config(str(path), subfolder=subfolder)).to(torch_dtype)

    assert "from_pretrained" not in DiT.__dict__, "SkyReelsV2Transformer3DModel defines its own from_pretrained"
    DiT.from_pretrained = staticmethod(build)
    try:
        yield
    finally:
        del DiT.from_pretrained


def _flex_with_kernel_options() -> None:

    from glancewam.model.modules.world_model import speedup_patch
    from torch.nn.attention.flex_attention import flex_attention

    assert speedup_patch._compiled_flex_attention is None, "flex attention was compiled before load()"

    def flex(q, k, v, block_mask):
        return flex_attention(q, k, v, block_mask=block_mask, kernel_options=FLEX_KERNEL_OPTIONS)

    speedup_patch._compiled_flex_attention = torch.compile(flex)


def _load_checkpoint(model) -> None:

    state = torch.load(CKPT, map_location="cpu", mmap=True, weights_only=True)
    owned = tuple(model._save_include_prefixes)
    stray = sorted(k for k in state if not k.startswith(owned))
    assert not stray, f"{CKPT}: {len(stray)} keys outside {owned}, e.g. {stray[:3]}"
    for prefix in owned:
        part = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        model.get_submodule(prefix.rstrip(".")).load_state_dict(part, strict=True)
    rest = sorted({k.split(".")[1] for k in model.state_dict() if not k.startswith(owned)})
    assert rest == ["vae"], f"weights neither in {CKPT.name} nor in the base VAE: backbone.{rest}"


def load(device: str = "cuda"):

    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    from glancewam.model.framework.base_framework import build_framework
    from glancewam.model.framework.share_tools import dict_to_namespace, read_mode_config

    config, _ = read_mode_config(CKPT)
    _check_config(config)
    world = config["framework"]["world_model"]
    assert world["compile_dit"], world
    world.update(base_wm=str(BASE), compile_dit=False, compile_vae=False, resident_text_table=False)
    cfg = dict_to_namespace(config)
    cfg.trainer.pretrained_checkpoint = None
    with _dit_from_config():
        model = build_framework(cfg)
    _load_checkpoint(model)
    _flex_with_kernel_options()
    model = model.to(torch.bfloat16).to(device).eval()
    model.wam = "glance"
    model.world_blocks = list(model.backbone.transformer.blocks)
    model.lora_targets = TARGETS
    return model


def compile_cores(model) -> None:
    pass



def model_image(obs: dict) -> np.ndarray:

    import cv2

    views = [np.ascontiguousarray(obs[key][::-1, ::-1]) for key in ("agentview_image", "robot0_eye_in_hand_image")]
    return np.concatenate([cv2.resize(view, (224, 224), interpolation=cv2.INTER_AREA) for view in views], axis=1)


class GlanceCodec(Codec):


    def __init__(self, stats: dict):
        self.high, self.low, self.mask = np.asarray(stats["max"]), np.asarray(stats["min"]), np.asarray(stats["mask"])
        assert self.mask.tolist() == [True] * 6 + [False], self.mask

    def normalize_proprio(self, proprio: np.ndarray) -> np.ndarray:
        return np.asarray(proprio, dtype=np.float32)

    def model_to_env(self, action: np.ndarray) -> np.ndarray:

        normalized = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        normalized[:, 6] = np.where(normalized[:, 6] < 0.5, 0, 1)
        raw = np.where(self.mask, 0.5 * (normalized + 1) * (self.high - self.low) + self.low, normalized)
        env = raw.astype(np.float32)
        env[:, 6] = 1.0 - 2.0 * (raw[:, 6] > 0.5)
        return env

    def env_to_model(self, env_action: np.ndarray) -> np.ndarray:

        env = np.asarray(env_action, dtype=np.float64)
        return np.where(self.mask, 2 * (env - self.low) / (self.high - self.low) - 1, (1 - env) / 2).astype(np.float32)


def codec() -> GlanceCodec:
    stats = json.loads((RUN / "dataset_statistics.json").read_text())
    assert list(stats) == ["franka"], list(stats)
    return GlanceCodec(stats["franka"]["action"])



def encode_instructions(instructions: list[str]) -> dict:

    from transformers import T5TokenizerFast, UMT5EncoderModel

    tokenizer = T5TokenizerFast.from_pretrained(str(BASE), subfolder="tokenizer")
    encoder = UMT5EncoderModel.from_pretrained(str(BASE), subfolder="text_encoder", torch_dtype=torch.bfloat16)
    encoder = encoder.to("cuda").eval()
    out = {}
    for instruction in instructions:
        tokens = tokenizer([instruction], padding="max_length", max_length=TEXT_LEN, truncation=True,
                           add_special_tokens=True, return_attention_mask=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            hidden = encoder(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask).last_hidden_state
        context = (hidden * tokens.attention_mask.unsqueeze(-1)).to(torch.bfloat16)[0]
        n = int(tokens.attention_mask.sum())
        assert n <= TEXT_ROWS and not context[TEXT_ROWS:].any(), f"{instruction!r}: {n} tokens > TEXT_ROWS {TEXT_ROWS}"
        out[instruction] = (context[:TEXT_ROWS].cpu(), tokens.attention_mask[0, :TEXT_ROWS].bool().cpu())
    return out


def _pad_text(rows: torch.Tensor) -> torch.Tensor:

    text = rows.new_zeros(rows.shape[0], TEXT_LEN, rows.shape[2])
    text[:, :TEXT_ROWS] = rows
    return text



def _encode(model, images: list, noise: torch.Tensor) -> torch.Tensor:

    backbone = model.backbone
    vae = backbone.vae
    device = next(vae.parameters()).device
    video, _ = backbone._preprocess_to_video(images, 1, device, vae.dtype, *backbone._vae_input_size)
    posterior = vae.encode(video).latent_dist
    latents = posterior.mean + posterior.std * noise.to(device, posterior.mean.dtype)
    shape = (1, vae.config.z_dim, 1, 1, 1)
    mean = torch.tensor(vae.config.latents_mean).view(shape).to(device, dtype=latents.dtype)
    std = torch.tensor(vae.config.latents_std).view(shape).to(device, dtype=latents.dtype)
    return ((latents - mean) / std).float()


def _goal_state(memory) -> tuple[bool, int]:

    if memory is None or memory["held"] == HOLD:
        return True, 0
    assert 0 < memory["held"] < HOLD, memory["held"]
    return False, memory["held"]


@torch.inference_mode()
def prepare(model, requests, contexts) -> dict:

    from PIL import Image

    for r in requests:
        window = r["window"]
        assert window.shape == (1, *IMAGE_HW, 3) and window.dtype == np.uint8, (window.shape, window.dtype)
    state = [_goal_state(r["memory"]) for r in requests]
    held_goal = torch.zeros(len(requests), *LATENT)
    for i, (imagines, _) in enumerate(state):
        if not imagines:
            held_goal[i] = torch.from_numpy(requests[i]["memory"]["goal"]).view(torch.bfloat16).float()
    noise = torch.cat([_noise(r["action_seed"], LATENT) for r in requests])
    device = model.device
    return {"z_obs": _encode(model, [[Image.fromarray(r["window"][-1])] for r in requests], noise),
            "text": _pad_text(torch.stack([contexts[r["instruction"]][0] for r in requests]).to(device)),
            "delta": torch.tensor([float(GOAL_ROWS - REPLAN * held) for _, held in state], device=device),
            "imagines": [imagines for imagines, _ in state], "held": [held for _, held in state],
            "held_goal": held_goal.to(device)}


def _rows(obs: dict, rows: list[int]) -> dict:
    index = torch.tensor(rows, device=obs["z_obs"].device)
    return {k: v[index] if torch.is_tensor(v) else [v[i] for i in rows] for k, v in obs.items()}


def generate(model, obs: dict, video_seeds) -> torch.Tensor:

    return model._generate_goal_latent(obs["z_obs"], obs["text"], seeds=[int(s) for s in video_seeds])


@torch.inference_mode()
def act(model, obs: dict, future: torch.Tensor, action_seeds) -> torch.Tensor:

    z = obs["z_obs"]
    batch = z.shape[0]
    assert tuple(future.shape) == (batch, *LATENT), tuple(future.shape)
    window = torch.cat([z, z, future.float()], dim=2)
    timestep = torch.zeros(batch, 3, device=z.device)
    timestep[:, 1] = 500.0
    with lora.frozen(model), torch.autocast("cuda", dtype=torch.bfloat16), model._sdpa_ctx_factory():
        feats, _ = model._run_dit(window.to(model.backbone.transformer.dtype), timestep, obs["text"], n_goal_frames=1)
    obs_tokens, goal_tokens = model._slice_obs_goal(feats, 2, 3)
    goal_tokens = model._add_goal_time_diff(goal_tokens, obs["delta"].view(batch, 1))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        chunk = model.action_model.predict_action(torch.cat([obs_tokens, goal_tokens], dim=1), None,
                                                  seeds=[int(s) for s in action_seeds])
    return chunk.float().cpu()


@torch.inference_mode()
def serve(model, requests, contexts, steps: int = NUM_STEPS) -> list:

    assert steps == NUM_STEPS, f"GlanceWAM serves its release's {NUM_STEPS} goal steps, not {steps}"
    obs = prepare(model, requests, contexts)
    goal = obs["held_goal"].clone()
    fresh = [i for i, imagines in enumerate(obs["imagines"]) if imagines]
    if fresh:
        goal[torch.tensor(fresh, device=goal.device)] = generate(model, _rows(obs, fresh),
                                                                 [requests[i]["video_seed"] for i in fresh])
    chunk = act(model, obs, goal, [r["action_seed"] for r in requests])
    goal_bits = goal.to(torch.bfloat16).cpu().view(torch.int16).numpy()
    obs_bits = obs["z_obs"].to(torch.bfloat16).cpu().view(torch.int16).numpy()
    replies = []
    for i, r in enumerate(requests):
        record = np.concatenate([obs_bits[i], goal_bits[i]], axis=1) if obs["imagines"][i] and r["record"] else None
        replies.append((chunk[i].numpy(), record, {"goal": goal_bits[i], "held": obs["held"][i] + 1}))
    return replies



def build_inputs(model, batch) -> dict:
    record = batch["video_latents"].to(model.device)
    return {"z_obs": record[:, :, 0:1].float(), "goal": record[:, :, 1:2].float(),
            "text": _pad_text(batch["context"].to(model.device))}


def world_loss(model, inputs) -> torch.Tensor:

    from glancewam.model.framework.wam.GlanceWAM import get_flow_xt_and_target_v, sample_train_sigma_t

    clean = torch.cat([inputs["z_obs"], inputs["goal"]], dim=2)
    batch = clean.shape[0]
    cond = torch.zeros(batch, 1, 2, 1, 1, device=clean.device)
    cond[:, :, 0] = 1.0
    sigma = sample_train_sigma_t(batch, model.sigma_sampling, clean.device)
    noisy, target = get_flow_xt_and_target_v(clean, sigma, cond)
    timestep = (1.0 - cond[:, 0, :, 0, 0]) * sigma.view(batch, 1) * 1000.0
    with torch.autocast("cuda", dtype=torch.bfloat16), model._sdpa_ctx_factory():
        _, velocity = model._run_dit(noisy.to(model.backbone.transformer.dtype), timestep, inputs["text"],
                                     n_goal_frames=0)
    return ((velocity[:, :, 1:].float() - target[:, :, 1:].float()) ** 2).mean(dim=(1, 2, 3, 4))
