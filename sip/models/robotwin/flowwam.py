from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

from sip.method import lora
from sip.paths import BASELINE_WEIGHTS, CACHE, BASELINE_CODE
from sip.models.libero.fastwam import draw_noise

CODE = BASELINE_CODE / "FlowWAM"
RELEASE = BASELINE_WEIGHTS / "FlowWAM"
CKPT = RELEASE / "flowwam_robotwin.safetensors"
STATS = RELEASE / "flowwam_robotwin_action_norm_stats.npz"
BASE = Path(os.environ["DIFFSYNTH_MODEL_BASE_PATH"])
VAE = BASE / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors"
T5 = BASE / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors"
TOKENIZER = BASE / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"
TEXT_CACHE = CACHE / "text_embeds_flowwam_robotwin.pt"

BENCH = "robotwin"
NUM_STEPS = 25
ACTION_STEPS = 50
SHIFT = 5.0
REPLAN = 25
HISTORY = (1, 1)
ACTION_TYPE = "qpos"
NOISE_SEED = 1
CAMERAS = ("head_camera", "left_camera", "right_camera")
CAMERA_WH = (320, 256)
IMAGE_HW = (384, 320)
CHUNK = 33
ACTION_HORIZON = 32
ACTION_DIM = 14
LATENT = (48, 3, 24, 20)
RECORD = (2, *LATENT)
FLOW_LOSS_WEIGHT, FLOW_MOTION_BOOST, REF_AUG = 0.1, 2.0, 0.1
TI2V_5B = {"has_image_input": False, "patch_size": [1, 2, 2], "in_dim": 48, "dim": 3072, "ffn_dim": 14336,
           "freq_dim": 256, "text_dim": 4096, "out_dim": 48, "num_heads": 24, "num_layers": 30, "eps": 1e-6,
           "seperated_timestep": True, "require_clip_embedding": False, "require_vae_embedding": False,
           "fuse_vae_embedding_in_latents": True}
EXPERT = {"action_dim": ACTION_DIM, "num_frames": CHUNK, "video_dim": 3072, "text_context_dim": 4096,
          "joint_state_dim": ACTION_DIM, "num_layers": 30, "dim": 1024, "num_heads": 16, "ffn_dim": 4096,
          "pred_target": "velocity", "use_rope": True, "proprio_mode": "text"}


def _release():

    for path in (CODE / "inference", CODE):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import diffsynth

    found = Path(diffsynth.__file__).resolve().parent.parent
    assert found == CODE.resolve(), f"diffsynth imports from {found}, not from the release code {CODE}"


def _dataset_module():

    if str(CODE / "inference") not in sys.path:
        sys.path.insert(0, str(CODE / "inference"))
    import dataset_action_robotwin

    found = Path(dataset_action_robotwin.__file__).resolve().parent
    assert found == (CODE / "inference").resolve(), found
    return dataset_action_robotwin



def model_image(obs: dict) -> np.ndarray:

    from PIL import Image

    w, h = CAMERA_WH
    frames = []
    for name in CAMERAS:
        image = obs["observation"][name]["rgb"]
        if image.shape[:2] != (h, w):
            image = np.array(Image.fromarray(image).resize((w, h), Image.BICUBIC))
        frames.append(image)
    tiled = _dataset_module().tshape_tile(*frames)
    assert tiled.shape == (*IMAGE_HW, 3) and tiled.dtype == np.uint8, (tiled.shape, tiled.dtype)
    return tiled


def proprio(obs: dict) -> np.ndarray:

    return np.asarray(obs["joint_action"]["vector"], dtype=np.float32)


class Codec:


    def __init__(self):
        self.stats = _dataset_module().ActionNormStats.load(str(STATS))
        assert self.stats.mean.shape == self.stats.std.shape == (ACTION_DIM,), (self.stats.mean.shape, self.stats.std.shape)

    def normalize_proprio(self, state: np.ndarray) -> np.ndarray:
        return self.stats.normalize(np.asarray(state, dtype=np.float32)).astype(np.float32)

    def model_to_env(self, action: np.ndarray) -> np.ndarray:
        return self.stats.denormalize(np.asarray(action, dtype=np.float32)).astype(np.float32)

    def env_to_model(self, env_action: np.ndarray) -> np.ndarray:
        return self.stats.normalize(np.asarray(env_action, dtype=np.float32)).astype(np.float32)


def codec() -> Codec:
    return Codec()



def _fp32_time_mlp(module: torch.nn.Module, state: dict, prefix: str) -> None:

    module.to(torch.float32)
    module.load_state_dict({k: state[f"{prefix}.{k}"] for k in module.state_dict()}, strict=True)
    assert all(state[f"{prefix}.{k}"].dtype == torch.float32 for k in module.state_dict()), prefix
    module.register_forward_pre_hook(lambda _m, args: tuple(a.float() if isinstance(a, torch.Tensor) else a for a in args))
    module.register_forward_hook(lambda _m, _args, out: out.bfloat16() if isinstance(out, torch.Tensor) else out)


def load(device: str = "cuda"):

    _release()
    from diffsynth.models.utils import init_weights_on_device
    from diffsynth.models.wan_video_dit import WanModel
    from diffsynth.models.wan_video_dit_dual_stream import FlowStreamModule
    from diffsynth.models.wan_video_vae import WanVideoVAE38
    from diffsynth.pipelines.wan_video_new import WanVideoPipeline
    from diffsynth.schedulers.flow_match import FlowMatchScheduler
    from diffsynth.vram_management.layers import WanAutoCastLayerNorm, enable_vram_management
    from action_dit import build_action_expert_idm
    from PIL import Image
    from safetensors.torch import load_file

    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    state = load_file(str(CKPT), device=str(device))
    groups = {"dit": {}, "flow_stream": {}, "action_expert": {}}
    for key, value in state.items():
        group = key.split(".", 1)[0] if key.startswith(("flow_stream.", "action_expert.")) else "dit"
        groups[group][key if group == "dit" else key.split(".", 1)[1]] = value
    del state

    with init_weights_on_device():
        dit = WanModel(**TI2V_5B)
    dit.load_state_dict(groups["dit"], strict=True, assign=True)
    dit = dit.to(dtype=torch.bfloat16).eval()
    flow_stream = FlowStreamModule(dit)
    flow_stream.load_state_dict(groups["flow_stream"], strict=True)
    flow_stream = flow_stream.to(device=device, dtype=torch.bfloat16).eval()
    _fp32_time_mlp(dit.time_embedding, groups["dit"], "time_embedding")
    _fp32_time_mlp(dit.time_projection, groups["dit"], "time_projection")
    norms = sum(isinstance(m, torch.nn.LayerNorm) for m in dit.modules())
    enable_vram_management(dit, module_map={torch.nn.LayerNorm: WanAutoCastLayerNorm},
                           module_config=dict(offload_dtype=torch.bfloat16, offload_device=device,
                                              onload_dtype=torch.bfloat16, onload_device=device,
                                              computation_dtype=torch.bfloat16, computation_device=device))
    assert norms == sum(isinstance(m, WanAutoCastLayerNorm) for m in dit.modules()) == 3 * 30 + 1, norms

    with init_weights_on_device():
        action_expert = build_action_expert_idm(**EXPERT)
    action_expert.load_state_dict(groups["action_expert"], strict=True, assign=True)
    action_expert = action_expert.to(device=device, dtype=torch.bfloat16).eval()

    with init_weights_on_device():
        vae = WanVideoVAE38()
    vae.load_state_dict(vae.state_dict_converter().from_civitai(load_file(str(VAE))), strict=True, assign=True)
    vae = vae.to(device=device, dtype=torch.bfloat16).eval()

    model = torch.nn.Module()
    model.dit, model.flow_stream, model.action_expert, model.vae = dit, flow_stream, action_expert, vae
    model = model.eval()
    model.device, model.torch_dtype = device, torch.bfloat16
    model.wam = "flowwam"
    model.world_blocks = list(dit.blocks)
    model.lora_targets = lora.TARGETS
    model.pipe = WanVideoPipeline(device=str(device), torch_dtype=torch.bfloat16)
    model.video_scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
    model.video_scheduler.set_timesteps(NUM_STEPS, shift=SHIFT)
    model.action_scheduler = FlowMatchScheduler(num_inference_steps=ACTION_STEPS, shift=SHIFT)
    model.train_scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
    model.train_scheduler.set_timesteps(1000, training=True)
    with torch.no_grad():
        white = model.pipe.preprocess_video([Image.new("RGB", (IMAGE_HW[1], IMAGE_HW[0]), (255, 255, 255))])
        model.flow_prefix = vae.encode(white, device=device).to(dtype=torch.bfloat16, device=device)
    return model


def compile_cores(model) -> None:
    pass


def encode_instructions(instructions: list[str], device: str = "cuda") -> dict:

    _release()
    from diffsynth.models.utils import init_weights_on_device
    from diffsynth.models.wan_video_text_encoder import WanTextEncoder
    from diffsynth.prompters import WanPrompter
    from safetensors.torch import load_file

    with init_weights_on_device():
        encoder = WanTextEncoder()
    encoder = encoder.eval()
    encoder.load_state_dict(load_file(str(T5)), strict=True, assign=True)
    encoder = encoder.to(device=device, dtype=torch.bfloat16)
    prompter = WanPrompter(tokenizer_path=str(TOKENIZER))
    prompter.fetch_models(encoder)
    prefix = _dataset_module().RoboTwinActionFlowDataset.CAMERA_PREFIX

    def encode(prompt: str):
        context = prompter.encode_prompt(prompt, positive=True, device=device)[0].to("cpu")
        _, mask = prompter.tokenizer(prompter.process_prompt(prompt, positive=True), return_mask=True,
                                     add_special_tokens=True)
        return context, mask[0].gt(0)

    out = {}
    with torch.no_grad():
        for instruction in instructions:
            out[instruction] = (*encode(prefix + instruction), *encode(instruction))
    return out


@torch.no_grad()
def prepare(model, requests, contexts) -> dict:

    from PIL import Image

    device, dtype = model.device, model.torch_dtype
    frames = []
    for r in requests:
        assert r["window"].shape == (1, *IMAGE_HW, 3), r["window"].shape
        tiled = Image.fromarray(r["window"][-1]).resize((IMAGE_HW[1], IMAGE_HW[0]), Image.BICUBIC)
        frames.append(model.pipe.preprocess_video([tiled]))
    rgb_prefix = model.vae.encode(torch.cat(frames), device=device).to(dtype=dtype, device=device)
    text = [contexts[r["instruction"]] for r in requests]
    return {"rgb_prefix": rgb_prefix, "flow_prefix": model.flow_prefix.expand(len(requests), -1, -1, -1, -1),
            "context": torch.stack([t[0] for t in text]).to(device, dtype),
            "action_context": torch.stack([t[2] for t in text]).to(device, dtype),
            "proprio": torch.from_numpy(np.stack([r["proprio"] for r in requests])).to(device, dtype)}


@torch.no_grad()
def generate(model, obs: dict, video_seeds) -> torch.Tensor:

    from diffsynth.pipelines.wan_video_dual_stream import model_fn_wan_video_dual_stream

    device, dtype = model.device, model.torch_dtype
    rgb = torch.cat([draw_noise(s, LATENT) for s in video_seeds]).to(dtype=dtype, device=device)
    flow = torch.cat([draw_noise(s + 1, LATENT) for s in video_seeds]).to(dtype=dtype, device=device)
    rgb[:, :, :1] = obs["rgb_prefix"]
    flow[:, :, :1] = obs["flow_prefix"]
    scheduler = model.video_scheduler
    for i, timestep in enumerate(scheduler.timesteps):
        rgb_pred, flow_pred = model_fn_wan_video_dual_stream(
            dit=model.dit, flow_stream=model.flow_stream, latents=rgb, flow_latents=flow,
            timestep=timestep.unsqueeze(0).to(dtype=dtype, device=device), context=obs["context"],
            fuse_vae_embedding_in_latents=True, use_gradient_checkpointing=False)
        rgb = scheduler.step(rgb_pred, scheduler.timesteps[i], rgb)
        flow = scheduler.step(flow_pred, scheduler.timesteps[i], flow)
        rgb[:, :, :1] = obs["rgb_prefix"]
        flow[:, :, :1] = obs["flow_prefix"]
    return torch.stack([rgb, flow], dim=1)


@torch.no_grad()
def act(model, obs: dict, future: torch.Tensor, action_seeds) -> torch.Tensor:

    from dual_stream_capture import capture_video_layer_features, concat_layer_feats

    device, dtype = model.device, model.torch_dtype
    future = future.to(device, dtype)
    zero = torch.full((1,), 0.0, dtype=dtype, device=device)
    with lora.frozen(model):
        feats = concat_layer_feats(capture_video_layer_features(
            dit=model.dit, flow_stream=model.flow_stream, latents=future[:, 0].contiguous(),
            flow_latents=future[:, 1].contiguous(), timestep=zero, context=obs["context"], fuse_vae_embedding_in_latents=True), 1)
    anchor = obs["proprio"]
    x = torch.cat([draw_noise(s, (CHUNK, ACTION_DIM)) for s in action_seeds]).to(device=device, dtype=dtype)
    x[:, 0] = anchor
    scheduler = model.action_scheduler
    for i, timestep in enumerate(scheduler.timesteps):
        velocity = model.action_expert(
            noisy_actions=x, timestep=timestep.unsqueeze(0).to(dtype=dtype, device=device).squeeze(),
            video_layer_feats=feats, text_context=obs["action_context"], joint_state=anchor,
            sigma=scheduler.sigmas[i].to(device=device, dtype=dtype).reshape(1), cond_timestep=zero,
            return_x0=False)
        x = scheduler.step(velocity, scheduler.timesteps[i], x)
        x[:, 0] = anchor
    return x[:, 1:].float().cpu()


def serve(model, requests, contexts, steps: int = NUM_STEPS) -> list:

    assert steps == NUM_STEPS, f"FlowWAM serves its release steps {NUM_STEPS}, not {steps}"
    obs = prepare(model, requests, contexts)
    future = generate(model, obs, [r["video_seed"] for r in requests])
    chunks = act(model, obs, future, [r["action_seed"] for r in requests])
    bits = future.cpu().view(torch.int16).numpy()
    return [(chunks[i].numpy(), bits[i] if r["record"] else None, None) for i, r in enumerate(requests)]



def build_inputs(model, batch) -> dict:

    latents = batch["video_latents"].to(model.device, model.torch_dtype, non_blocking=True)
    assert tuple(latents.shape[1:]) == RECORD, (tuple(latents.shape), RECORD)
    return {"rgb": latents[:, 0].contiguous(), "flow": latents[:, 1].contiguous(),
            "context": batch["context"].to(model.device, model.torch_dtype, non_blocking=True)}


def world_loss(model, inputs: dict) -> torch.Tensor:

    from diffsynth.pipelines.wan_video_dual_stream import model_fn_wan_video_dual_stream

    rgb0, flow0 = inputs["rgb"].clone(), inputs["flow"].clone()
    device, batch = rgb0.device, rgb0.shape[0]
    scheduler = model.train_scheduler
    with torch.no_grad():
        deviation = (flow0 - flow0[:, :, 0:1]).abs().mean(dim=1, keepdim=True)
        motion = 1.0 + FLOW_MOTION_BOOST * (deviation / deviation.amax(dim=(2, 3, 4), keepdim=True).clamp(min=1e-6))
    timestep = scheduler.timesteps[torch.randint(0, scheduler.num_train_timesteps, (batch,))].to(
        dtype=model.torch_dtype, device=device)
    scale = random.random() * REF_AUG
    for stream in (rgb0, flow0):
        stream[:, :, :1] = stream[:, :, :1] + scale * torch.randn_like(stream[:, :, :1])
    rgb_noise, flow_noise = torch.randn_like(rgb0), torch.randn_like(flow0)
    rgb = scheduler.add_noise(rgb0, rgb_noise, timestep)
    flow = scheduler.add_noise(flow0, flow_noise, timestep)
    rgb[:, :, :1] = rgb0[:, :, :1]
    flow[:, :, :1] = flow0[:, :, :1]
    rgb_pred, flow_pred = model_fn_wan_video_dual_stream(
        dit=model.dit, flow_stream=model.flow_stream, latents=rgb, flow_latents=flow, timestep=timestep,
        context=inputs["context"], fuse_vae_embedding_in_latents=True, use_gradient_checkpointing=True)
    future = torch.ones(1, 1, LATENT[1], 1, 1, device=device, dtype=torch.float32)
    future[:, :, :1] = 0.0
    rgb_se = (rgb_pred.float() - (rgb_noise - rgb0).float()) ** 2 * future
    rgb_loss = rgb_se.sum(dim=(1, 2, 3, 4)) / future.expand_as(rgb_se).sum(dim=(1, 2, 3, 4)).clamp(min=1)
    flow_se = (flow_pred.float() - (flow_noise - flow0).float()) ** 2 * future * motion
    flow_loss = flow_se.sum(dim=(1, 2, 3, 4)) / (motion * future).expand_as(flow_se).sum(dim=(1, 2, 3, 4)).clamp(min=1)
    grid = scheduler.timesteps.to(device=device, dtype=torch.float32)
    weight = scheduler.linear_timesteps_weights.to(device=device, dtype=torch.float32)[
        (grid.unsqueeze(0) - timestep.float().unsqueeze(1)).abs().argmin(dim=1)]
    return ((1.0 - FLOW_LOSS_WEIGHT) * rgb_loss + FLOW_LOSS_WEIGHT * flow_loss) * weight
