from __future__ import annotations

import importlib
import json
import os
import random
import sys
import types
from pathlib import Path

import numpy as np
import yaml

from sip.envs import decision_seeds
from sip.paths import ROBOTWIN_MANIFESTS

ROOT = Path(os.environ["ROBOTWIN_ROOT"])
SETTINGS = ("demo_clean", "demo_randomized")
EVAL_START = 100000
SKIP_CAMERAS = ("front_camera",)
WORKERS_PER_GPU = 4


def prepare() -> str:

    import torch

    assert torch.cuda.is_available(), "RoboTwin needs CUDA (cuRobo plans the expert and 'ee' actions on the GPU)"
    torch.zeros(1, device="cuda")
    from curobo.wrap.reacher.motion_gen import MotionGen

    import warp as wp

    if not hasattr(wp, "torch"):
        wp.torch = types.SimpleNamespace(**{name: getattr(wp, name, None) for name in (
            "from_torch", "to_torch", "dtype_from_torch", "dtype_to_torch", "device_from_torch", "device_to_torch",
            "stream_from_torch", "stream_to_torch")})
    import sapien.render

    render_device = str(sapien.render.RenderSystem(device="cuda:0").device)
    os.chdir(ROOT)
    for path in (str(ROOT), str(ROOT / "description" / "utils")):
        if path not in sys.path:
            sys.path.insert(0, path)
    from envs.camera import camera


    def update_picture(self):
        if self.collect_wrist_camera:
            self.left_camera.take_picture()
            self.right_camera.take_picture()
        for name, cam in zip(self.static_camera_name, self.static_camera_list):
            if name not in SKIP_CAMERAS:
                cam.take_picture()

    def get_rgba(self):
        res = {}

        def rgba(cam):
            return (cam.get_picture("Color") * 255).clip(0, 255).astype("uint8")

        if self.collect_wrist_camera:
            res["left_camera"] = {"rgba": rgba(self.left_camera)}
            res["right_camera"] = {"rgba": rgba(self.right_camera)}
        for cam, name in zip(self.static_camera_list, self.static_camera_name):
            if name in SKIP_CAMERAS or (name == "head_camera" and not self.collect_head_camera):
                continue
            res[name] = {"rgba": rgba(cam)}
        return res

    camera.Camera.update_picture = update_picture
    camera.Camera.get_rgba = get_rgba
    return render_device


def step_limits() -> dict[str, int]:
    return yaml.safe_load((ROOT / "task_config" / "_eval_step_limit.yml").read_text())


def tasks() -> list[str]:
    return sorted(step_limits())


def env_args(task: str, setting: str, eval_mode: bool) -> dict:

    from envs._GLOBAL_CONFIGS import CONFIGS_PATH

    args = yaml.load((ROOT / "task_config" / f"{setting}.yml").read_text(), Loader=yaml.FullLoader)
    args.update(task_name=task, task_config=setting, ckpt_setting="sip")
    embodiments = yaml.load(Path(CONFIGS_PATH, "_embodiment_config.yml").read_text(), Loader=yaml.FullLoader)
    cameras = yaml.load(Path(CONFIGS_PATH, "_camera_config.yml").read_text(), Loader=yaml.FullLoader)
    head = args["camera"]["head_camera_type"]
    args["head_camera_h"], args["head_camera_w"] = cameras[head]["h"], cameras[head]["w"]
    (embodiment,) = args["embodiment"]
    robot_file = embodiments[embodiment]["file_path"]
    args["left_robot_file"] = args["right_robot_file"] = robot_file
    args["dual_arm_embodied"] = True
    config = yaml.load(Path(robot_file, "config.yml").read_text(), Loader=yaml.FullLoader)
    args["left_embodiment_config"] = args["right_embodiment_config"] = config
    args.update(eval_mode=eval_mode, render_freq=0, eval_video_log=False, policy_name="sip")
    return args


def make_env(task: str):

    return getattr(importlib.import_module(f"envs.{task}"), task)()


def _clutter_region() -> list[list[float]]:

    from envs._base_task import Base_Task

    return [list(Base_Task.get_cluttered_table.__defaults__[i]) for i in (1, 2)]


def _set_clutter_region(region) -> None:
    from envs._base_task import Base_Task

    defaults = list(Base_Task.get_cluttered_table.__defaults__)
    defaults[1], defaults[2] = list(region[0]), list(region[1])
    Base_Task.get_cluttered_table.__defaults__ = tuple(defaults)


def restore_play_once_fields(task: str, env) -> None:

    from envs.utils import ArmTag, get_face_prod

    if task == "open_laptop":
        env.arm_tag = ArmTag("left" if get_face_prod(env.laptop.get_pose().q, [1, 0, 0], [1, 0, 0]) > 0 else "right")
    elif task in ("place_object_scale", "put_object_cabinet"):
        env.arm_tag = ArmTag("right" if env.object.get_pose().p[0] > 0 else "left")
        if task == "put_object_cabinet":
            env.origin_z = env.object.get_pose().p[2]


def instructions(task: str, info: dict, seed: int, index: int) -> dict[str, str]:

    from generate_episode_instructions import generate_episode_descriptions

    random.seed(seed)
    (pools,) = generate_episode_descriptions(task, [info], 100)
    return {kind: pools[kind][index] for kind in ("seen", "unseen")}


def build_manifest(task: str, setting: str, start: int, accept: int, eval_mode: bool, log=None) -> list[dict]:

    from envs.utils.create_actor import UnStableError

    args = env_args(task, setting, eval_mode)
    env = make_env(task)
    entries, seed = [], start
    while len(entries) < accept:
        try:
            env.setup_demo(now_ep_num=len(entries), seed=seed, is_test=True, **args)
            info = env.play_once()
            ok = bool(env.plan_success and env.check_success())
        except Exception as error:
            ok, info = False, {"error": f"{type(error).__name__}: {error}"}
        env.close_env()
        kept = {}
        if ok:
            region = _clutter_region()
            try:
                env.setup_demo(now_ep_num=len(entries), seed=seed, is_test=True, **args)
            except UnStableError:
                env.close_env()
                seed += 1
                continue
            index = int(np.random.choice(100))
            entries.append({"task": task, "setting": setting, "seed": seed, "info": info["info"], "index": index,
                            "instructions": instructions(task, info["info"], seed, index), "clutter_region": region})
            env.close_env(clear_cache=(len(entries) + 1) % args["clear_cache_freq"] == 0)
            kept = {"entry": entries[-1]}
        if log is not None:
            log(json.dumps({"task": task, "setting": setting, "seed": seed, "ok": ok, "accepted": len(entries), **kept}))
        seed += 1
    return entries


def setup_episode(env, args: dict, entry: dict, instruction: str) -> None:

    _set_clutter_region(entry["clutter_region"])
    env.setup_demo(now_ep_num=0, seed=entry["seed"], is_test=True, **args)
    index = int(np.random.choice(100))
    assert index == entry["index"], (f"{entry['task']}/{entry['setting']} seed {entry['seed']}: the rebuilt scene drew "
                                     f"instruction index {index}, its manifest {entry['index']}")
    restore_play_once_fields(entry["task"], env)
    env.set_instruction(instruction=instruction)
    if not args["eval_mode"]:
        env.step_lim = step_limits()[entry["task"]]



EVAL = {"name": "eval", "start": 100000, "accept": 100, "eval_mode": True, "instruction_type": "unseen"}
COLLECT = {"name": "collect", "accept": 50, "eval_mode": False, "instruction_type": "seen"}
COLLECT_CLEAN = {"name": "collect_clean", "settings": ("demo_clean",), "accept": 100, "eval_mode": False,
                 "instruction_type": "seen"}


def collect_start(round_index: int, pair: int) -> int:
    return 10_000_000 * (round_index + 1) + 100_000 * pair


def manifest_dir(protocol: dict, round_index: int | None = None) -> Path:
    return ROBOTWIN_MANIFESTS / (protocol["name"] if round_index is None else f"{protocol['name']}_r{round_index}")


def jobs(directory: Path, protocol: dict, *, noise: str, noise_seed, record: bool) -> list[dict]:

    out = []
    for task in tasks():
        for setting in protocol.get("settings", SETTINGS):
            manifest = json.loads((directory / f"{task}__{setting}.json").read_text())
            assert manifest["meta"]["eval_mode"] == protocol["eval_mode"], (directory, task, setting)
            entries = manifest["entries"][:protocol["accept"]]
            assert len(entries) == protocol["accept"], (directory, task, setting, len(entries))
            for entry in entries:
                out.append({"bench": "robotwin", "task": task, "setting": setting, "eval_mode": protocol["eval_mode"],
                            "seed": entry["seed"], "policy_seed": entry["seed"], "entry": entry,
                            "instruction": entry["instructions"][protocol["instruction_type"]],
                            "noise": noise, "noise_seed": noise_seed, "record": record})
    return out


def training_jobs(wam, round_index: int) -> list[dict]:

    import subprocess

    from sip.paths import bench_env

    protocol = getattr(wam, "COLLECT", COLLECT)
    out = manifest_dir(protocol, round_index)
    if not all((out / f"{t}__{s}.json").exists() for t in tasks() for s in protocol.get("settings", SETTINGS)):
        subprocess.run([sys.executable, "-m", "sip.envs.robotwin", "set", "--protocol", protocol["name"], "--round",
                        str(round_index)], check=True, env={**os.environ, **bench_env("robotwin")})
    return jobs(out, protocol, noise="fresh", noise_seed=None, record=True)


def eval_jobs(noise_seed: int) -> list[dict]:

    return jobs(manifest_dir(EVAL), EVAL, noise="fixed", noise_seed=noise_seed, record=False)



def run_episode(env, args, job, conn, codec, wam, worker_id):

    setup_episode(env, args, job["entry"], job["instruction"])
    frames_, stride = wam.HISTORY
    span = (frames_ - 1) * stride + 1
    recent: list[np.ndarray] = []
    proprios, actions, decisions = [], [], []
    events, imagined = [], []
    memory = None
    pending: list[np.ndarray] = []
    obs = env.get_obs()
    while env.take_action_cnt < env.step_lim:
        recent = (recent + [wam.model_image(obs)])[-span:]
        proprio = wam.proprio(obs)
        if job["record"]:
            proprios.append(proprio)
        if not pending:
            video_seed, action_seed = decision_seeds(job, len(decisions))
            window = np.stack([recent[max(0, len(recent) - 1 - stride * (frames_ - 1 - i))] for i in range(frames_)])
            conn.send({"window": window, "proprio": codec.normalize_proprio(proprio), "instruction": job["instruction"],
                       "video_seed": video_seed, "action_seed": action_seed, "record": bool(job["record"]),
                       "memory": memory, "worker": worker_id})
            model_chunk, record, memory = conn.recv()
            if record is not None:
                events.append(len(decisions))
                imagined.append(record)
            pending = list(codec.model_to_env(model_chunk)[:wam.REPLAN])
            decisions.append((int(env.take_action_cnt), video_seed, action_seed))
        action = pending.pop(0)
        env.take_action(action, action_type=wam.ACTION_TYPE)
        actions.append(action)
        if env.eval_success:
            break
        obs = env.get_obs()
    if job["record"]:
        proprios.append(wam.proprio(env.get_obs()))
    return {"success": bool(env.eval_success), "steps": int(env.take_action_cnt),
            "proprio": np.asarray(proprios, np.float32), "action": np.asarray(actions, np.float32),
            "decisions": decisions, "events": events, "imagined": imagined}



def build_set(protocol: dict, round_index: int | None, gpus: list[int], per_gpu: int = 3) -> None:

    import subprocess
    import time

    out_dir = manifest_dir(protocol, round_index)
    todo = []
    for t, task in enumerate(tasks()):
        for s, setting in enumerate(SETTINGS):
            out = out_dir / f"{task}__{setting}.json"
            if out.exists() or setting not in protocol.get("settings", SETTINGS):
                continue
            start = protocol["start"] if round_index is None else collect_start(round_index, 2 * t + s)
            todo.append((out, [sys.executable, "-m", "sip.envs.robotwin", "manifest", "--task", task, "--setting", setting,
                               "--start", str(start), "--accept", str(protocol["accept"]), "--out", str(out)]
                         + ([] if protocol["eval_mode"] else ["--collection"])))
    slots = [g for g in gpus for _ in range(per_gpu)]
    print(f"{len(todo)} manifests to build in {out_dir} on {len(slots)} slots", flush=True)
    running: dict[int, tuple] = {}
    while todo or running:
        for slot, gpu in enumerate(slots):
            if slot in running or not todo:
                continue
            out, cmd = todo.pop(0)
            out.parent.mkdir(parents=True, exist_ok=True)
            log = open(out.with_suffix(".stdout"), "a")
            running[slot] = (out, cmd, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                        env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}), log)
        time.sleep(5)
        for slot in list(running):
            out, cmd, proc, log = running[slot]
            if proc.poll() is None:
                continue
            log.close()
            del running[slot]
            assert proc.returncode == 0 and out.exists(), f"{out.name} failed: {out.with_suffix('.stdout')}"
            print(f"built {out.name}", flush=True)


def main(argv=None) -> None:

    import argparse

    protocols = {p["name"]: p for p in (EVAL, COLLECT, COLLECT_CLEAN)}
    parser = argparse.ArgumentParser(description="RoboTwin seed manifests")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("set")
    b.add_argument("--protocol", choices=list(protocols), required=True)
    b.add_argument("--round", type=int, default=None, help="the collection round (0: the released model's)")
    b.add_argument("--gpus", default=os.environ.get("SIP_GPUS", "0,1,2,3"))
    m = sub.add_parser("manifest")
    m.add_argument("--task", required=True)
    m.add_argument("--setting", choices=SETTINGS, required=True)
    m.add_argument("--start", type=int, required=True)
    m.add_argument("--accept", type=int, required=True)
    m.add_argument("--collection", action="store_true", help="eval_mode off: the seen textures")
    m.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "set":
        assert (args.protocol != "eval") == (args.round is not None), "--round goes with a collection protocol"
        build_set(protocols[args.protocol], args.round, [int(g) for g in args.gpus.split(",")])
        return
    prepare()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".log"), "w") as log:
        entries = build_manifest(args.task, args.setting, args.start, args.accept, eval_mode=not args.collection,
                                 log=lambda line: (log.write(line + "\n"), log.flush()))
    meta = {"schema": 1, "task": args.task, "setting": args.setting, "start": args.start, "accept": args.accept,
            "eval_mode": not args.collection, "root": str(ROOT)}
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"meta": meta, "entries": entries}))
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
