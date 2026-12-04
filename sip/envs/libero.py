from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from sip.envs import decision_seeds
from sip.paths import CACHE

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
FASTWAM_STEPS = {"libero_spatial": 400, "libero_object": 400, "libero_goal": 400, "libero_10": 700}
STANDARD_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
PLUS_BUDGETS = {"paper": STANDARD_STEPS, "extended": FASTWAM_STEPS}
ENV_SEED = 42
RELEASE_NOISE_SEED = 42
EPISODES_PER_TASK = 128
WAIT_STEPS = 30
DUMMY_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
TASKS_FILE = CACHE / "libero_tasks.json"
VARIANTS_FILE = CACHE / "libero_plus_variants.json"



def center_crop_resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    pil_image = Image.fromarray(image)
    src_w, src_h = pil_image.size
    scale = max(width / src_w, height / src_h)
    resized = pil_image.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
    rw, rh = resized.size
    left = max((rw - width) // 2, 0)
    top = max((rh - height) // 2, 0)
    cropped = resized.crop((left, top, left + width, top + height))
    return np.asarray(cropped, dtype=np.uint8)


def model_image(obs: dict) -> np.ndarray:

    agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    return np.concatenate([center_crop_resize(agent, 224, 224), center_crop_resize(wrist, 224, 224)], axis=1)


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def sim_state(obs: dict) -> np.ndarray:
    return np.concatenate(
        (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
    ).astype(np.float32)



def make_env(suite_name: str, task_id: int):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    return env, task.language, suite.get_task_init_states(task_id)


def run_episode(env, instruction, init_states, job, conn, codec, wam):
    env.seed(int(job["env_seed"]))
    obs = env.reset()
    if job["init_id"] >= 0:
        obs = env.set_init_state(init_states[int(job["init_id"])])
    for _ in range(WAIT_STEPS):
        obs, _, done, _ = env.step(DUMMY_ACTION)

    frames_, stride = wam.HISTORY
    span = (frames_ - 1) * stride + 1
    recent: list[np.ndarray] = []
    proprios, actions, decisions = [], [], []
    events, imagined = [], []
    memory = None
    pending: list[np.ndarray] = []
    done = False
    for step in range(job["max_steps"]):
        recent = (recent + [wam.model_image(obs)])[-span:]
        proprio = sim_state(obs)
        if job["record"]:
            proprios.append(proprio)
        if not pending:
            video_seed, action_seed = decision_seeds(job, len(decisions))
            window = np.stack([recent[max(0, len(recent) - 1 - stride * (frames_ - 1 - i))] for i in range(frames_)])
            conn.send({"window": window, "proprio": codec.normalize_proprio(proprio), "instruction": instruction,
                       "video_seed": video_seed, "action_seed": action_seed, "record": bool(job["record"]),
                       "memory": memory})
            model_chunk, record, memory = conn.recv()
            if record is not None:
                events.append(len(decisions))
                imagined.append(record)
            pending = list(codec.model_to_env(model_chunk)[:wam.REPLAN])
            decisions.append((step, video_seed, action_seed))
        action = pending.pop(0)
        obs, _, done, _ = env.step(action.tolist())
        actions.append(action)
        if done:
            break
    if job["record"]:
        proprios.append(sim_state(obs))
    return {"success": bool(done), "steps": len(actions), "proprio": np.asarray(proprios, np.float32),
            "action": np.asarray(actions, np.float32), "decisions": decisions, "events": events,
            "imagined": imagined}



def write_tasks() -> None:

    from libero.libero import benchmark

    out = {}
    for suite_name in SUITES:
        suite = benchmark.get_benchmark_dict()[suite_name]()
        out[suite_name] = [{"task_id": i, "name": suite.get_task(i).name, "language": suite.get_task(i).language}
                           for i in range(suite.n_tasks)]
    TASKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    TASKS_FILE.write_text(json.dumps(out))


def base_task(suite: str, variant_name: str, originals: dict) -> dict:

    matches = [t for t in originals[suite]
               if variant_name == t["name"] or variant_name.startswith(t["name"] + "_")]
    assert matches, f"no original task for {suite}/{variant_name}"
    return max(matches, key=lambda t: len(t["name"]))


def plus_variants() -> list[dict]:

    from libero.libero import benchmark, get_libero_path

    classification = json.loads(
        (Path(get_libero_path("benchmark_root")) / "benchmark" / "task_classification.json").read_text()
    )
    originals = json.loads(TASKS_FILE.read_text())
    variants = []
    for suite_name in SUITES:
        suite = benchmark.get_benchmark_dict()[suite_name]()
        index = {suite.get_task(i).name: i for i in range(suite.n_tasks)}
        for entry in classification[suite_name]:
            base = base_task(suite_name, entry["name"], originals)
            if entry["category"] == "Language Instructions":
                instruction = suite.get_task(index[entry["name"]]).language
            else:
                instruction = base["language"]
            variants.append({
                "suite": suite_name, "task_id": index[entry["name"]], "name": entry["name"],
                "category": entry["category"], "difficulty": entry["difficulty_level"],
                "base_task": base["task_id"], "instruction": instruction,
            })
    return variants


def write_variants() -> None:

    VARIANTS_FILE.write_text(json.dumps(plus_variants()))


def libero_eval_jobs() -> list[dict]:

    jobs = []
    for suite in SUITES:
        for task_id in range(10):
            for init_id in range(50):
                jobs.append({"suite": suite, "task_id": task_id, "init_id": init_id, "env_seed": ENV_SEED,
                             "policy_seed": len(jobs), "noise": "fixed", "noise_seed": RELEASE_NOISE_SEED,
                             "record": False, "max_steps": FASTWAM_STEPS[suite]})
    return jobs


def plus_eval_jobs(steps: dict) -> list[dict]:

    return [{"suite": v["suite"], "task_id": v["task_id"], "init_id": 0, "env_seed": ENV_SEED,
             "policy_seed": k, "noise": "fixed", "noise_seed": RELEASE_NOISE_SEED, "record": False,
             "category": v["category"], "base_task": v["base_task"], "instruction": v["instruction"],
             "max_steps": steps[v["suite"]]}
            for k, v in enumerate(json.loads(VARIANTS_FILE.read_text()))]


def training_jobs(round_index: int) -> list[dict]:

    base = 10_000_000 * (round_index + 1)
    jobs = []
    for suite in SUITES:
        for task_id in range(10):
            for _ in range(EPISODES_PER_TASK):
                seed = base + len(jobs)
                jobs.append({"suite": suite, "task_id": task_id, "init_id": -1, "env_seed": seed, "policy_seed": seed,
                             "noise": "fresh", "noise_seed": None, "record": True, "max_steps": FASTWAM_STEPS[suite]})
    return jobs


def eval_jobs(name: str, plus_budget: str) -> list[dict]:

    if name == "libero":
        return libero_eval_jobs()
    assert name == "libero_plus", name
    return plus_eval_jobs(PLUS_BUDGETS[plus_budget])
