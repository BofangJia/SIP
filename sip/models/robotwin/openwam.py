from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

from sip.method import lora
from sip.paths import BASELINE_WEIGHTS, CACHE, BASELINE_CODE
from sip.models.libero.fastwam import draw_noise

CODE = BASELINE_CODE / "OpenWAM"
RELEASE = BASELINE_WEIGHTS / "OpenWAM-robotwin_dual_system_idm"
CKPT = RELEASE / "checkpoint_step_9890.safetensors"
TEXT_CACHE = CACHE / "text_embeds_openwam_robotwin.pt"

BENCH = "robotwin"
NUM_STEPS = 10
SHIFT = 5.0
REPLAN = 32
HISTORY = (1, 1)
ACTION_TYPE = "ee"
NOISE_SEED = 42
CAMERAS = ("head_camera", "left_camera", "right_camera")
IMAGE_HW = (384, 320)
VIDEO_FRAMES, ACTION_FRAMES = 9, 33
ACTION_HORIZON, ACTION_DIM = 32, 20
RECORD = (48, 3, 24, 20)
DIT_CACHE = {"cosine_threshold": 0.99, "max_consecutive_skips": 3}


def _release() -> None:
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    import openwam

    found = Path(openwam.__file__).resolve().parent.parent
    assert found == CODE.resolve(), f"openwam imports from {found}, not from the release code {CODE}"


def _release_file(relative: str):

    name = "openwam_release_" + relative.replace("/", "_").removesuffix(".py")
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, CODE / relative)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


def prompt(instruction: str) -> str:

    return _release_file("benchmarks/robotwin/prompt_template.py").format_prompt_for_inference(instruction)



def model_image(obs: dict) -> np.ndarray:

    from PIL import Image

    _release()
    from openwam.dataloader.transforms.multiview import assemble_multiview_layout

    frames = {name: Image.fromarray(obs["observation"][name]["rgb"]) for name in CAMERAS}
    image = np.asarray(assemble_multiview_layout(frames, camera_layout=list(CAMERAS), out_h=IMAGE_HW[0],
                                                 out_w=IMAGE_HW[1]))
    assert image.shape == (*IMAGE_HW, 3) and image.dtype == np.uint8, (image.shape, image.dtype)
    return image


def proprio(obs: dict) -> np.ndarray:

    endpose = obs["endpose"]
    return _release_file("benchmarks/utils/action_conversion.py").robotwin_endpose_to_eef20d(
        endpose["left_endpose"], endpose["right_endpose"], endpose["left_gripper"], endpose["right_gripper"])


class Codec:


    def __init__(self):
        from omegaconf import OmegaConf

        _release()
        from openwam.dataloader.transforms.normalize import YAML_TO_NORM_MODE, Normalizer, load_mode_stats

        data = OmegaConf.load(RELEASE / "config.yaml").dataloader
        assert (data.normalize_mode, data.action_mode, bool(data.unify_action)) == ("min-max", "eef", False), data
        assert not data.get("binary_action_dims"), data.get("binary_action_dims")
        self.normalizer = Normalizer(mode=YAML_TO_NORM_MODE[data.normalize_mode],
                                     stats=load_mode_stats(str(RELEASE / "normalization_stats.npy"), data.action_mode))
        self.conversion = _release_file("benchmarks/utils/action_conversion.py")

    def normalize_proprio(self, state: np.ndarray) -> np.ndarray:
        return self.normalizer.normalize(np.asarray(state, dtype=np.float32))

    def model_to_env(self, action: np.ndarray) -> np.ndarray:

        physical = self.normalizer.unnormalize(np.asarray(action, dtype=np.float32))
        return np.stack([self.conversion.eef20d_to_ee16d(row) for row in physical])

    def env_to_model(self, env_action: np.ndarray) -> np.ndarray:
        action = np.asarray(env_action, dtype=np.float32)
        rot6d = self.conversion.quat_xyzw_to_rot6d
        eef = np.concatenate([action[:, 0:3], rot6d(action[:, 3:7]), action[:, 7:8],
                              action[:, 8:11], rot6d(action[:, 11:15]), action[:, 15:16]], axis=1)
        return self.normalizer.normalize(eef.astype(np.float32))


def codec() -> Codec:
    return Codec()



def load(device: str = "cuda"):

    from accelerate import init_empty_weights
    from omegaconf import DictConfig, OmegaConf

    _release()
    from openwam.deploy.denoise_schedule import make_schedule
    from openwam.deploy.model_loader import _build_normalizer
    from openwam.model import build_architecture, resolve_architecture_config
    from openwam.model.video_backbone.wan.shared.diffusion.flow_match import FlowMatchScheduler

    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    cfg = OmegaConf.load(RELEASE / "config.yaml")
    resolved = resolve_architecture_config(cfg.model)
    assert (resolved.canonical.framework, resolved.canonical.variant) == ("dual_system", "idm"), resolved.canonical
    params = dict(resolved.params)
    vb = params.get("video_backbone") or {}
    params["video_backbone"] = OmegaConf.to_container(vb, resolve=True) if isinstance(vb, DictConfig) else dict(vb)
    params["video_backbone"]["_source"] = OmegaConf.to_container(cfg.model.video_backbone, resolve=True)
    params["video_backbone"]["_ckpt_dir"] = str(RELEASE)
    with init_empty_weights():
        model = build_architecture(resolved.registry_name, params)
    model.load_checkpoint(str(CKPT))
    assert not any(p.device.type == "meta" for p in model.parameters()), "parameters left on the meta device"
    model.set_dtype_device(torch.bfloat16, device)
    model.eval()
    model.attach_normalizer(_build_normalizer(cfg, str(RELEASE)))
    model.binary_command_dims = tuple(int(d) for d in (OmegaConf.select(cfg, "dataloader.binary_action_dims") or ()))

    vb, ab = model.video_backbone, model.action_backbone
    found = (bool(model.uses_proprioception), int(model.action_dim), vb.video_attention_mask_mode,
             float(vb.shift_video), float(ab.shift_action), model.binary_command_dims,
             model._resolve_inactive_action_dims(None, device), model.mot_driver is not None)
    assert found == (True, ACTION_DIM, "first_frame_causal", SHIFT, SHIFT, (), None, True), found
    model.wam = "openwam"
    model.world_blocks = list(vb.dit.blocks)
    model.lora_targets = lora.TARGETS
    model.schedule = make_schedule("sync", video_scheduler=model.video_scheduler,
                                   action_scheduler=model.action_scheduler, num_steps=NUM_STEPS, shift=SHIFT,
                                   shift_video=SHIFT)
    model.train_scheduler = FlowMatchScheduler("Wan")
    model.train_scheduler.set_timesteps(1000, training=True, shift=SHIFT)
    return model


def compile_cores(model) -> None:
    pass


def encode_instructions(instructions: list[str]) -> dict:

    _release()
    from openwam.model.video_backbone.wan.encode import encode_text

    model = load()
    vb = model.video_backbone
    out = {}
    with torch.no_grad():
        for instruction in instructions:
            context, seq_lens = encode_text([prompt(instruction)], tokenizer=vb._tokenizer, text_encoder=vb.text_encoder,
                                            device=model.device)
            out[instruction] = (context[0].to("cpu"), torch.arange(context.shape[1]) < int(seq_lens[0]))
    return out


@torch.no_grad()
def prepare(model, requests, contexts) -> dict:

    from PIL import Image

    vb, device, dtype = model.video_backbone, model.device, model.dtype
    first, context, seq_lens = [], [], []
    for r in requests:
        assert r["window"].shape == (1, *IMAGE_HW, 3), r["window"].shape
        text, mask = contexts[r["instruction"]][:2]
        key = prompt(r["instruction"])
        cache = {key: (text[None].to(device, dtype), mask.sum().reshape(1).to(device))}
        inputs = vb.preprocess_input_for_inference(
            prompt=key, first_frame_image=[Image.fromarray(r["window"][-1])], num_frames=VIDEO_FRAMES,
            height=IMAGE_HW[0], width=IMAGE_HW[1], seed=r["video_seed"], num_inference_steps=NUM_STEPS, shift=SHIFT,
            tiled=True, prompt_embed_cache=cache)
        assert inputs["fuse_vae_embedding_in_latents"] and inputs["num_clean_prefix_frames"] == 0
        first.append(inputs["first_frame_latents"])
        context.append(inputs["context"])
        seq_lens.append(inputs["seq_lens"])
    proprio = torch.from_numpy(np.stack([r["proprio"] for r in requests])).to(device=device, dtype=dtype)
    cond = model._append_proprio_context_token(
        {"context": torch.cat(context), "seq_lens": torch.cat(seq_lens), "first_frame_latents": torch.cat(first),
         "fuse_vae_embedding_in_latents": True, "num_clean_prefix_frames": 0}, proprio)
    return {"cond": cond}


def _video_inputs(cond: dict, rows=None) -> dict:

    keys = ("context", "context_mask", "first_frame_latents")
    picked = {k: cond[k] if rows is None else cond[k][rows] for k in keys}
    return {**picked, "fuse_vae_embedding_in_latents": True, "num_clean_prefix_frames": 0}


@torch.no_grad()
def generate(model, obs: dict, video_seeds) -> torch.Tensor:

    from openwam.deploy.optimizations import DiTVelocityCache

    device, dtype = model.device, model.dtype
    first = obs["cond"]["first_frame_latents"]
    latents = torch.cat([draw_noise(s, RECORD) for s in video_seeds]).to(dtype=dtype, device=device)
    latents[:, :, :first.shape[2]] = first
    caches = [DiTVelocityCache(**DIT_CACHE) for _ in video_seeds]
    scale = float(model.video_scheduler.num_train_timesteps)
    for (t_v, _), (t_next, _) in zip(model.schedule[:-1], model.schedule[1:]):
        sigma, sigma_next = t_v / scale, t_next / scale
        if sigma == sigma_next:
            continue
        fresh = [b for b, cache in enumerate(caches) if cache.should_recompute(sigma)]
        velocity = torch.empty_like(latents)
        if fresh:
            rows = torch.tensor(fresh, device=device)
            computed = model._run_video_only_backbone(
                {**_video_inputs(obs["cond"], rows), "latents": latents[rows],
                 "timestep": torch.tensor([t_v] * len(fresh), dtype=dtype, device=device)})
            for j, b in enumerate(fresh):
                caches[b].update(computed[j:j + 1], sigma)
        for b, cache in enumerate(caches):
            velocity[b] = cache.get_cached()[0]
        latents = latents + velocity * (sigma_next - sigma)
        latents = latents.clone()
        latents[:, :, :first.shape[2]] = first
    return latents


@torch.no_grad()
def act(model, obs: dict, future: torch.Tensor, action_seeds) -> torch.Tensor:

    vb, ab, driver = model.video_backbone, model.action_backbone, model.mot_driver
    device, dtype = model.device, model.dtype
    cond = obs["cond"]
    batch = future.shape[0]
    with lora.frozen(model):
        vstate = vb.prepare(use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False,
                            **_video_inputs(cond), latents=future.to(device, dtype),
                            timestep=torch.zeros(batch, dtype=dtype, device=device))
        kv, key_len, prefix_mask = driver.prefill_video_cache(vstate)
    action = torch.cat([torch.randn(1, ACTION_HORIZON, ACTION_DIM, device=device, dtype=dtype,
                                    generator=torch.Generator(device=device).manual_seed(int(s))) for s in action_seeds])
    scale = float(model.action_scheduler.num_train_timesteps)
    for (_, t_a), (_, t_next) in zip(model.schedule[:-1], model.schedule[1:]):
        sigma, sigma_next = t_a / scale, t_next / scale
        if sigma == sigma_next:
            continue
        state = ab.prepare_state(action, torch.tensor([t_a], dtype=dtype, device=device),
                                 context=cond["context"], context_mask=cond["context_mask"])
        state = driver.run_action_with_video_cache(state, video_kv_cache=kv, video_seq_len=key_len,
                                                   prefix_kv_mask=prefix_mask)
        action = model.action_scheduler.flow_step(ab.extract_prediction(state), sigma, sigma_next, action)
    return action.float().cpu()


def serve(model, requests, contexts, steps: int = NUM_STEPS) -> list:

    assert steps == NUM_STEPS, f"OpenWAM serves its release steps {NUM_STEPS}, not {steps}"
    obs = prepare(model, requests, contexts)
    future = generate(model, obs, [r["video_seed"] for r in requests])
    chunks = act(model, obs, future, [r["action_seed"] for r in requests])
    bits = future.cpu().view(torch.int16).numpy()
    return [(chunks[i].numpy(), bits[i] if r["record"] else None, None) for i, r in enumerate(requests)]



def build_inputs(model, batch) -> dict:

    device, dtype = model.device, model.dtype
    latents = batch["video_latents"].to(device, dtype, non_blocking=True)
    assert tuple(latents.shape[1:]) == RECORD, (tuple(latents.shape), RECORD)
    cond = model._append_proprio_context_token(
        {"context": batch["context"].to(device, dtype, non_blocking=True),
         "context_mask": batch["context_mask"].to(device, torch.bool, non_blocking=True),
         "first_frame_latents": latents[:, :, :1].contiguous()},
        batch["proprio"][:, 0].to(device, dtype, non_blocking=True))
    return {"latents": latents, "cond": cond}


def world_loss(model, inputs: dict) -> torch.Tensor:

    import torch.nn.functional as F

    x = inputs["latents"]
    batch, device, dtype = x.shape[0], x.device, model.dtype
    scheduler = model.train_scheduler
    ids = torch.randint(0, len(scheduler.timesteps), (batch,))
    sigma = scheduler.sigmas[ids].to(dtype=dtype, device=device).view(batch, 1, 1, 1, 1)
    noise = torch.randn_like(x)
    noisy = (1 - sigma) * x + sigma * noise
    noisy[:, :, 0:1] = inputs["cond"]["first_frame_latents"]
    pred = model._run_video_only_backbone(
        {**_video_inputs(inputs["cond"]), "latents": noisy,
         "timestep": scheduler.timesteps[ids].to(dtype=dtype, device=device)},
        use_gradient_checkpointing=True)
    per_frame = F.mse_loss(pred[:, :, 1:].float(), (noise - x)[:, :, 1:].float(), reduction="none").mean(dim=(1, 3, 4))
    return per_frame.mean(dim=1) * scheduler.linear_timesteps_weights[ids].to(dtype=torch.float32, device=device)
