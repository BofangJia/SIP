from __future__ import annotations

import argparse
import json

from sip.envs import libero, rollout
from sip.models import BACKENDS, backend
from sip.paths import EVALS

SETS = {"libero": "libero", "libero_plus": "plus", "robotwin": "robotwin"}


def eval_jobs(name: str, wam, plus_budget: str) -> list[dict]:
    if name == "robotwin":
        from sip.envs import robotwin

        return robotwin.eval_jobs(wam.NOISE_SEED)
    return libero.eval_jobs(name, plus_budget)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=BACKENDS, required=True)
    parser.add_argument("--name", required=True, help="output directory under evals/")
    parser.add_argument("--sets", nargs="+", choices=list(SETS), required=True)
    parser.add_argument("--lora", default=None, help="adapter checkpoint (the released model without it)")
    parser.add_argument("--plus-budget", choices=libero.PLUS_BUDGETS, default="paper",
                        help="LIBERO-Plus control-step budget (default: paper); excludes settling steps")
    args = parser.parse_args()
    wam = backend(args.model)
    assert all((SETS[name] == "robotwin") == (wam.BENCH == "robotwin") for name in args.sets), (args.model, args.sets)
    out = EVALS / args.name
    noise_seed = wam.NOISE_SEED if wam.BENCH == "robotwin" else libero.RELEASE_NOISE_SEED
    for name in args.sets:
        target = out / name
        protocol = {"noise_seed": noise_seed, "denoise_steps": wam.NUM_STEPS}
        if name != "robotwin":
            protocol.update(max_steps=libero.PLUS_BUDGETS[args.plus_budget] if name == "libero_plus"
                            else libero.FASTWAM_STEPS, wait_steps=libero.WAIT_STEPS)
        if name == "libero_plus":
            protocol["plus_budget"] = args.plus_budget
        protocol_file = target / "protocol.json"
        if protocol_file.exists() or (target / "DONE").exists() or (target / "episodes.jsonl").exists():
            saved = json.loads(protocol_file.read_text())
            if saved != protocol:
                raise ValueError(f"{protocol_file} records {saved}, requested {protocol}. "
                                 "Use a new --name for a different evaluation protocol.")
        if (target / "DONE").exists():
            continue
        target.mkdir(parents=True, exist_ok=True)
        protocol_file.write_text(json.dumps(protocol, indent=2))
        rollout.launch(eval_jobs(name, wam, args.plus_budget), target, SETS[name], args.model, args.lora)
        (target / "DONE").write_text(json.dumps({"model": args.model, "lora": args.lora, **protocol}))


if __name__ == "__main__":
    main()
