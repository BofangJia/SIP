from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from sip.method.data import Pack, pack
from sip.envs import libero, rollout
from sip.models import BACKENDS, backend
from sip.paths import CHECKPOINTS, ROLLOUTS


def collect(collection: Path, wam, model: str, round_index: int, lora_path: str | None) -> None:

    if not (collection / "DONE").exists():
        if wam.BENCH == "robotwin":
            from sip.envs import robotwin

            jobs = robotwin.training_jobs(wam, round_index)
        else:
            jobs = libero.training_jobs(round_index)
        rollout.launch(jobs, collection, wam.BENCH, model, lora_path)
        pack(collection, model)
        (collection / "DONE").write_text(json.dumps({"lora": lora_path}))
    shutil.rmtree(collection / "episodes", ignore_errors=True)
    if wam.BENCH == "libero":
        scenes: dict = {}
        for e in Pack(collection / "pack").episodes:
            scenes.setdefault((e["suite"], e["task_id"]), set()).add(e["env_seed"])
        found = {len(s) for s in scenes.values()}
        assert found == {libero.EPISODES_PER_TASK}, (
            f"{collection} has {sorted(found)} initial states per task, not {libero.EPISODES_PER_TASK}")
    needed = [collection / "pack" / "meta.json", collection / "pack" / "imagined.bin"]
    needed += [collection / "contexts.pt"] if wam.BENCH == "robotwin" else []
    missing = [p.name for p in needed if not p.exists()]
    assert not missing, f"{collection} has no {', '.join(missing)}: give the run a new --round0 to collect round 0 again"


def summary(collection: Path, ckpt: Path) -> dict:

    episodes = Pack(collection / "pack").episodes
    success = np.array([e["success"] for e in episodes], dtype=bool)
    decisions = np.array([e["n_decisions"] for e in episodes])
    log = json.loads((ckpt / "train_log.json").read_text())
    return {"collection": {"episodes": len(episodes), "success": float(success.mean()),
                           "decisions_to_success": float(decisions[success].mean()),
                           "decisions_to_failure": float(decisions[~success].mean()) if (~success).any() else None},
            "train": {"steps": log[-1]["step"] + 1, "first": log[0], "last": log[-1]}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--model", choices=BACKENDS, required=True)
    parser.add_argument("--round0", required=True, help="the released model's collection (shared by the model's runs)")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0, help="training seed")
    parser.add_argument("--port", type=int, default=29517, help="torchrun master port (distinct for parallel runs)")
    args = parser.parse_args()
    wam = backend(args.model)
    gpus = os.environ["SIP_GPUS"]
    summary_path = CHECKPOINTS / args.run / "rounds.json"
    summaries = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for r in range(args.rounds):
        lora_path = None if r == 0 else str(CHECKPOINTS / args.run / f"round_{r}" / "lora.pt")
        collection = ROLLOUTS / args.round0 if r == 0 else ROLLOUTS / args.run / f"round_{r}"
        ckpt = CHECKPOINTS / args.run / f"round_{r + 1}"
        if not (ckpt / "lora.pt").exists():
            collect(collection, wam, args.model, r, lora_path)
            cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={len(gpus.split(','))}",
                   f"--master_port={args.port}", "-m", "sip.method.train", "--model", args.model,
                   "--pack", str(collection / "pack"), "--out", str(ckpt), "--seed", str(args.seed)]
            cmd += ["--init-lora", lora_path] if lora_path else []
            cmd += ["--contexts", str(collection / "contexts.pt")] if wam.BENCH == "robotwin" else []
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpus})
        if str(r + 1) not in summaries:
            summaries[str(r + 1)] = summary(collection, ckpt)
            summary_path.write_text(json.dumps(summaries, indent=1))
        print(f"[round {r + 1}] {json.dumps(summaries[str(r + 1)])}", flush=True)


if __name__ == "__main__":
    main()
