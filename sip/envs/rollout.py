from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import time
from multiprocessing.connection import wait
from pathlib import Path

import numpy as np

from sip.envs import episode_name

RENEWED = 75


def env_key(job: dict) -> tuple:

    if job.get("bench") == "robotwin":
        return job["task"], job["setting"], job["eval_mode"]
    return job["suite"], job["task_id"]



def _save_episode(path: Path, job, episode: dict, instruction: str):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        proprio=episode["proprio"],
        action=episode["action"],
        decisions=np.asarray(episode["decisions"], np.int64).reshape(-1, 3),
        events=np.asarray(episode["events"], np.int64),
        imagined=np.stack(episode["imagined"]),
        success=np.asarray(episode["success"]),
        meta=np.asarray(json.dumps({**job, "instruction": instruction, "steps": episode["steps"]})),
    )
    os.replace(tmp, path)


def worker_main(worker_id: str, gpu: int, jobs, results, conn, out_dir: str, model_name: str, bench: str = "libero"):
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    if bench == "robotwin":
        from sip.envs import robotwin

        robotwin.prepare()
    else:
        from sip.envs import libero
    from sip.models import backend

    wam = backend(model_name)
    codec = wam.codec()
    episodes_dir = Path(out_dir) / "episodes"
    env, current, episodes_on_env = None, None, 0
    while True:
        block = jobs.get()
        if block is None:
            break
        for job in block:
            key = env_key(job)
            if key != current:
                if bench == "robotwin":
                    env, args = robotwin.make_env(job["task"]), robotwin.env_args(*key)
                else:
                    if env is not None:
                        env.close()
                    env, task_language, init_states = libero.make_env(*key)
                current, episodes_on_env = key, 0
            start = time.time()
            if bench == "robotwin":
                instruction = job["instruction"]
                episode = robotwin.run_episode(env, args, job, conn, codec, wam, worker_id)
                episodes_on_env += 1
                env.close_env(clear_cache=episodes_on_env % args["clear_cache_freq"] == 0)
            else:
                instruction = job.get("instruction", task_language)
                episode = libero.run_episode(env, instruction, init_states, job, conn, codec, wam)
            if job["record"]:
                _save_episode(episodes_dir / f"{episode_name(job)}.npz", job, episode, instruction)
            result = {**job, "name": episode_name(job), "instruction": instruction,
                      "success": episode["success"], "steps": episode["steps"],
                      "decisions": len(episode["decisions"]),
                      "seconds": time.time() - start,
                      "worker": worker_id}
            results.put(result)
        if bench == "robotwin":
            results.close()
            results.join_thread()
            os._exit(RENEWED)
    conn.send(None)
    if env is not None and bench != "robotwin":
        env.close()



WORKERS_PER_GPU = int(os.environ.get("SIP_WORKERS_PER_GPU", "32"))
BUCKETS = tuple(int(b) for b in os.environ.get("SIP_BUCKETS", "8,16,24,32").split(","))


def server_main(gpu: int, conns, lora_path: str | None, max_wait: float, ready, model_name: str,
                contexts_path: str | None = None):
    import torch

    from sip.models import backend
    from sip.models.text import load as load_text_cache

    torch._dynamo.config.automatic_dynamic_shapes = False
    torch._dynamo.config.cache_size_limit = 64
    wam = backend(model_name)
    model = wam.load()
    if lora_path:
        from sip.method import lora

        lora.load(model, lora_path)
    wam.compile_cores(model)
    contexts = load_text_cache(Path(contexts_path) if contexts_path else wam.TEXT_CACHE)
    ready.set()

    max_batch = BUCKETS[-1]
    live = set(conns)
    pending: dict = {}
    first_pending = 0.0
    stats = {"batches": 0, "decisions": 0, "padded": 0, "gpu_seconds": 0.0}

    def run_batch():
        items = list(pending.items())[:max_batch]
        size = next(b for b in BUCKETS if b >= len(items))
        padded = items + [items[0]] * (size - len(items))
        start = time.time()
        replies = wam.serve(model, [m for _, m in padded], contexts, wam.NUM_STEPS)
        stats["gpu_seconds"] += time.time() - start
        stats["batches"] += 1
        stats["decisions"] += len(items)
        stats["padded"] += size - len(items)
        for i, (c, _) in enumerate(items):
            c.send(replies[i])
            del pending[c]
        if stats["batches"] % 200 == 0:
            print(f"[server gpu{gpu}] {json.dumps(stats)} mean batch "
                  f"{stats['decisions'] / stats['batches']:.1f}", flush=True)

    while live:
        waited = time.time() - first_pending
        if pending and (len(pending) >= min(max_batch, len(live)) or waited >= max_wait):
            run_batch()
            first_pending = time.time()
            continue
        waiting = [c for c in live if c not in pending]
        timeout = None if not pending else max(0.0, max_wait - waited)
        for c in wait(waiting, timeout=timeout):
            message = c.recv()
            if message is None:
                live.discard(c)
                continue
            if not pending:
                first_pending = time.time()
            pending[c] = message
    print(f"[server gpu{gpu}] {json.dumps(stats)}", flush=True)



def run(jobs: list[dict], out_dir: Path, model: str, gpus=(0, 1, 2, 3), workers_per_gpu: int = WORKERS_PER_GPU,
        lora_path: str | None = None, max_wait: float = 0.4, block: int = 5, contexts: str | None = None):

    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    out_dir = Path(out_dir)
    (out_dir / "episodes").mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "episodes.jsonl"
    done = set()
    if log_path.exists():
        done = {json.loads(line)["name"] for line in log_path.read_text().splitlines() if line.strip()}
    todo = [j for j in jobs if episode_name(j) not in done]
    benches = {j.get("bench", "libero") for j in jobs}
    assert len(benches) == 1, f"one bench per run, not {sorted(benches)}"
    (bench,) = benches
    by_task: dict = {}
    for job in todo:
        by_task.setdefault(env_key(job), []).append(job)
    blocks = [group[i:i + (len(group) if bench == "robotwin" else block)]
              for group in by_task.values() for i in range(0, len(group), len(group) if bench == "robotwin" else block)]
    rng = np.random.default_rng(0)
    rng.shuffle(blocks)
    print(f"{len(todo)} episodes to run ({len(done)} already done) in {len(blocks)} blocks", flush=True)
    if not todo:
        return

    job_queue, results = ctx.Queue(), ctx.Queue()
    job_queue.cancel_join_thread()
    for b in blocks:
        job_queue.put(b)

    def start_worker(worker_id: str):
        gpu, child = pipes[worker_id]
        w = ctx.Process(target=worker_main,
                        args=(worker_id, gpu, job_queue, results, child, str(out_dir), model, bench),
                        name=f"worker-{worker_id}", daemon=True)
        w.start()
        return w

    servers, workers, pipes = [], {}, {}
    for gpu in gpus:
        pairs = [ctx.Pipe() for _ in range(workers_per_gpu)]
        ready = ctx.Event()
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        server = ctx.Process(target=server_main,
                             args=(gpu, [p[0] for p in pairs], lora_path, max_wait, ready, model, contexts),
                             name=f"server-gpu{gpu}", daemon=True)
        server.start()
        servers.append((server, ready))
        for k, (_, child) in enumerate(pairs):
            pipes[f"g{gpu}w{k}"] = gpu, child
            workers[f"g{gpu}w{k}"] = start_worker(f"g{gpu}w{k}")
        while not ready.wait(timeout=10):
            assert server.exitcode is None, f"server-gpu{gpu} exited with {server.exitcode} while loading"
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    for _ in workers:
        job_queue.put(None)

    start, finished, successes = time.time(), 0, 0

    def record(result: dict, log) -> None:
        nonlocal finished, successes
        log.write(json.dumps(result) + "\n")
        log.flush()
        finished += 1
        successes += int(result["success"])
        if finished % 50 == 0 or finished == len(todo):
            rate = finished / (time.time() - start)
            print(f"{finished}/{len(todo)} success {successes / finished:.4f} "
                  f"{rate * 60:.1f} ep/min", flush=True)

    def to_replace(p) -> bool:

        return bench == "robotwin" and p.exitcode == RENEWED

    with open(log_path, "a") as log:
        while finished < len(todo):
            for worker_id, w in list(workers.items()):
                if to_replace(w):
                    os.environ["CUDA_VISIBLE_DEVICES"] = str(pipes[worker_id][0])
                    workers[worker_id] = start_worker(worker_id)
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            processes = list(workers.values()) + [s for s, _ in servers]
            if any(p.exitcode not in (None, 0) and not to_replace(p) for p in processes):
                break
            try:
                result = results.get(timeout=60)
            except queue.Empty:
                if not any(w.is_alive() or to_replace(w) for w in workers.values()):
                    break
                continue
            record(result, log)
    processes = list(workers.values()) + [s for s, _ in servers]
    if finished < len(todo):
        crashed = [f"{p.name} exit {p.exitcode}" for p in processes if p.exitcode not in (None, 0)]
        for p in processes:
            p.terminate()
        raise RuntimeError(f"{len(todo) - finished} of {len(todo)} episodes not run ({', '.join(crashed) or 'all workers exited'}, "
                           f"exit -9 = killed, e.g. out of memory). Rerunning resumes by episode name")
    for worker_id, w in workers.items():
        w.join()
        if w.exitcode == RENEWED:
            pipes[worker_id][1].send(None)
    for server, _ in servers:
        server.join()



def launch(jobs: list[dict], out: Path, bench: str, model: str, lora_path: str | None = None) -> None:

    from sip.paths import bench_env

    out.mkdir(parents=True, exist_ok=True)
    jobs_file = out / "jobs.json"
    jobs_file.write_text(json.dumps(jobs))
    env = {**os.environ, **bench_env(bench)}
    cmd = [sys.executable, "-m", "sip.envs.rollout", "--jobs-file", str(jobs_file), "--out", str(out), "--model", model]
    if bench == "robotwin":
        listed = out / "instructions.txt"
        listed.write_text("\n".join(sorted({j["instruction"] for j in jobs})) + "\n")
        subprocess.run([sys.executable, "-m", "sip.models.text", "--model", model, "--instructions-file", str(listed),
                        "--out", str(out / "contexts.pt")], check=True, env=env)
        cmd += ["--contexts", str(out / "contexts.pt")]
    if lora_path:
        cmd += ["--lora", lora_path]
    subprocess.run(cmd, check=True, env=env)


def main():
    from sip.models import BACKENDS

    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs-file", type=Path, required=True, help="JSON list of episode jobs (sip.envs)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=BACKENDS, required=True)
    parser.add_argument("--lora", default=None, help="the policy's adapters (the released model without them)")
    parser.add_argument("--contexts", default=None, help="the run's own text contexts (default: the backend's TEXT_CACHE)")
    args = parser.parse_args()
    jobs = json.loads(args.jobs_file.read_text())
    if jobs[0].get("bench") == "robotwin":
        from sip.envs.robotwin import WORKERS_PER_GPU as workers
    else:
        workers = WORKERS_PER_GPU
    run(jobs, args.out, args.model, gpus=tuple(int(g) for g in os.environ["SIP_GPUS"].split(",")),
        workers_per_gpu=workers, lora_path=args.lora, contexts=args.contexts)


if __name__ == "__main__":
    main()
