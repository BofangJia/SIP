import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

DATA = Path(os.environ["SIP_DATA"])
ROLLOUTS = DATA / "rollouts"
CHECKPOINTS = DATA / "checkpoints"
EVALS = DATA / "evals"
CACHE = DATA / "cache"
ROBOTWIN_MANIFESTS = DATA / "robotwin" / "manifests"
TEXT_CACHE = CACHE / "text_embeds.pt"

BASELINE_CODE = Path(os.environ["SIP_BASELINE_CODE"])
BASELINE_WEIGHTS = Path(os.environ["SIP_BASELINE_WEIGHTS"])

BENCH_LIBERO = {
    "libero": (Path(os.environ["LIBERO_ROOT"]), CACHE / "libero_config"),
    "plus": (Path(os.environ["LIBERO_PLUS_ROOT"]), CACHE / "libero_plus_config"),
}


def bench_env(bench: str) -> dict[str, str]:

    if bench == "robotwin":
        return {"PYTHONPATH": str(REPO)}
    root, config = BENCH_LIBERO[bench]
    return {"PYTHONPATH": f"{REPO}:{root}", "LIBERO_CONFIG_PATH": str(config)}
