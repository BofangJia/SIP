from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from sip.models import BACKENDS, backend, text
from sip.paths import bench_env


def libero(model: str) -> None:
    from sip.envs.libero import TASKS_FILE, VARIANTS_FILE

    wam = backend(model)
    assert wam.BENCH == "libero", f"{model} runs on {wam.BENCH}"
    for path, function, bench in ((TASKS_FILE, "write_tasks", "libero"), (VARIANTS_FILE, "write_variants", "plus")):
        if not path.exists():
            subprocess.run([sys.executable, "-c", f"from sip.envs.libero import {function}\n{function}()"], check=True,
                           env={**os.environ, **bench_env(bench)})
    instructions = [t["language"] for suite in json.loads(TASKS_FILE.read_text()).values() for t in suite]
    instructions += [v["instruction"] for v in json.loads(VARIANTS_FILE.read_text())]
    text.update(model, instructions, wam.TEXT_CACHE)


def robotwin() -> None:
    subprocess.run([sys.executable, "-m", "sip.envs.robotwin", "set", "--protocol", "eval"], check=True,
                   env={**os.environ, **bench_env("robotwin")})


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="bench", required=True)
    sub.add_parser("libero").add_argument("--model", choices=BACKENDS, required=True)
    sub.add_parser("robotwin")
    args = parser.parse_args()
    libero(args.model) if args.bench == "libero" else robotwin()


if __name__ == "__main__":
    main()
