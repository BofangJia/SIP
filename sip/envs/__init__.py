from __future__ import annotations

import numpy as np


def episode_name(job: dict) -> str:
    if job.get("bench") == "robotwin":
        return f"{job['task']}_{job['setting']}_s{job['seed']}_p{job['policy_seed']}"
    return f"{job['suite']}_t{job['task_id']}_i{job['init_id']}_e{job['env_seed']}_p{job['policy_seed']}"


def decision_seeds(job: dict, k: int) -> tuple[int, int]:

    if job["noise"] == "fixed":
        return job["noise_seed"], job["noise_seed"]
    assert job["noise"] == "fresh", job["noise"]
    video_seed, action_seed = np.random.SeedSequence([job["policy_seed"], k]).generate_state(2)
    return int(video_seed), int(action_seed)
