from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from sip.method import lora
from sip.method.data import DecisionDataset
from sip.models import BACKENDS, backend, recorded
from sip.models.text import load as load_text_cache

STEPS, BATCH, ACCUM, LR, WARMUP = 1200, 8, 2, 1e-4, 100


def all_reduce_mean(params) -> None:

    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    flat = torch.cat([p.grad.reshape(-1) for p in params]).cpu()
    dist.all_reduce(flat)
    flat /= dist.get_world_size()
    offset = 0
    for p in params:
        p.grad.copy_(flat[offset:offset + p.numel()].view_as(p))
        offset += p.numel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=BACKENDS, required=True)
    parser.add_argument("--pack", type=Path, required=True, help="the round's collection")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init-lora", type=Path, default=None, help="continue from these adapters")
    parser.add_argument("--seed", type=int, default=0, help="training seed")
    parser.add_argument("--contexts", type=Path, default=None,
                        help="the collection's own text contexts (a RoboTwin round, default: the backend's TEXT_CACHE)")
    args = parser.parse_args()
    wam = backend(args.model)
    packed = recorded(json.loads((args.pack / "meta.json").read_text())["model"])
    assert packed == args.model, f"{args.pack} holds {packed}'s rollouts, not {args.model}'s"

    dist.init_process_group("gloo")
    rank = dist.get_rank()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    for turn in range(dist.get_world_size()):
        if turn == rank:
            model = wam.load()
        dist.barrier()
    model.requires_grad_(False)
    if args.init_lora is not None:
        lora.load(model, args.init_lora)
    else:
        torch.manual_seed(args.seed)
        lora.inject(model)
    torch.manual_seed(args.seed * 1000 + rank)
    params = list(lora.parameters(model).values())
    lo = torch.stack([p.detach().cpu().double().sum() for p in params])
    hi = lo.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    assert torch.equal(lo, hi), "the adapters differ across ranks"
    for p in params:
        p.requires_grad_(True)
    model.train()
    optimizer = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.999), weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))

    dataset = DecisionDataset(args.pack, wam.codec(), load_text_cache(args.contexts or wam.TEXT_CACHE),
                              length=STEPS * ACCUM * BATCH, seed=args.seed * 1000 + rank)
    batches = iter(torch.utils.data.DataLoader(dataset, batch_size=BATCH, num_workers=2, persistent_workers=True,
                                               prefetch_factor=4, pin_memory=True))
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        success = np.array([ep["success"] for ep in dataset.pack.episodes], bool)
        print(f"{sum(p.numel() for p in params) / 1e6:.1f}M adapter parameters, {int(success.sum())}/{len(success)} "
              f"rollouts successful, {int((dataset.p > 0).sum())} decisions supervised", flush=True)
        (args.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))

    start = time.time()
    logs = []
    for step in range(STEPS):
        loss_sum = 0.0
        for _ in range(ACCUM):
            loss = wam.world_loss(model, wam.build_inputs(model, next(batches))).mean()
            (loss / ACCUM).backward()
            loss_sum += float(loss.detach()) / ACCUM
        all_reduce_mean(params)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        if rank == 0 and (step % 20 == 0 or step == STEPS - 1):
            record = {"step": step, "loss": loss_sum, "lr": schedule.get_last_lr()[0], "grad_norm": float(grad_norm),
                      "s_per_step": (time.time() - start) / (step + 1),
                      "mem_gb": torch.cuda.max_memory_allocated() / 2**30}
            logs.append(record)
            print(json.dumps(record), flush=True)
    if rank == 0:
        lora.save(model, args.out / "lora.pt", {"model": args.model, "steps": STEPS, "seed": args.seed,
                                                "pack": str(args.pack)})
        (args.out / "train_log.json").write_text(json.dumps(logs))
        print(f"saved {args.out / 'lora.pt'} after {time.time() - start:.0f} s", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
