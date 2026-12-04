from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

def pack(collection_dir: Path, model: str) -> Path:
    from sip.models import backend

    collection_dir = Path(collection_dir)
    out = collection_dir / "pack"
    out.mkdir(exist_ok=True)
    record = tuple(backend(model).RECORD)
    names = sorted(p.stem for p in (collection_dir / "episodes").glob("*.npz") if not p.stem.endswith(".tmp"))
    episodes = []
    proprios, decision_steps = [], []
    row_count = step_count = decision_count = 0
    with open(out / "imagined.bin", "wb") as imagined:
        for name in names:
            with np.load(collection_dir / "episodes" / f"{name}.npz") as ep:
                n_decisions = len(ep["imagined"])
                assert ep["imagined"].shape[1:] == record, (name, ep["imagined"].shape, record)
                imagined.write(np.ascontiguousarray(ep["imagined"], np.int16).tobytes())
                decision_steps.append(ep["decisions"][ep["events"], 0].astype(np.int32))
                meta = json.loads(str(ep["meta"]))
                n_steps = len(ep["action"])
                assert len(ep["proprio"]) == n_steps + 1, name
                if meta.get("bench") == "robotwin":
                    where = {"task": meta["task"], "setting": meta["setting"], "seed": meta["seed"]}
                else:
                    where = {"suite": meta["suite"], "task_id": meta["task_id"], "category": meta.get("category"),
                             "env_seed": meta["env_seed"], "max_steps": meta["max_steps"]}
                episodes.append({
                    "name": name, "success": bool(ep["success"]), "instruction": meta["instruction"], **where,
                    "frame_start": row_count, "step_start": step_count, "n_steps": n_steps,
                    "decision_start": decision_count, "n_decisions": n_decisions,
                })
                proprios.append(ep["proprio"])
                row_count += n_steps + 1
                step_count += n_steps
                decision_count += n_decisions
    np.save(out / "decision_step.npy", np.concatenate(decision_steps))
    np.save(out / "proprio.npy", np.concatenate(proprios).astype(np.float32))
    (out / "episodes.json").write_text(json.dumps(episodes))
    (out / "meta.json").write_text(json.dumps({"model": model, "record": list(record)}))
    return out


class Pack:
    def __init__(self, path: Path):
        path = Path(path)
        self.path = path
        self.episodes = json.loads((path / "episodes.json").read_text())
        self.meta = json.loads((path / "meta.json").read_text())
        self.proprio = np.load(path / "proprio.npy")
        self.decision_step = np.load(path / "decision_step.npy")
        self._imagined = None

    def imagined(self, decision: int) -> torch.Tensor:

        if self._imagined is None:
            self._imagined = np.memmap(self.path / "imagined.bin", dtype=np.int16, mode="r").reshape(
                -1, *self.meta["record"])
        return torch.from_numpy(np.array(self._imagined[decision])).view(torch.bfloat16)


def decision_sample(pack: Pack, ep: dict, d: int, codec, contexts: dict) -> dict:

    step = int(pack.decision_step[d])
    proprio = codec.normalize_proprio(pack.proprio[ep["frame_start"] + step])
    context, context_mask = contexts[ep["instruction"]][:2]
    return {
        "video_latents": pack.imagined(d),
        "proprio": torch.from_numpy(proprio).unsqueeze(0),
        "context": context,
        "context_mask": context_mask,
    }


def task_groups(episodes: list[dict]) -> list[list[int]]:

    groups: dict = {}
    for i, ep in enumerate(episodes):
        groups.setdefault(ep["task"] if "task" in ep else (ep["suite"], ep["task_id"]), []).append(i)
    return [groups[g] for g in sorted(groups)]


def decision_probabilities(episodes: list[dict]) -> np.ndarray:

    w = np.array([float(ep["success"]) for ep in episodes])
    out = [np.zeros(ep["n_decisions"]) for ep in episodes]
    for group in task_groups(episodes):
        total = w[group].sum()
        if total <= 0:
            continue
        for i in group:
            out[i][:] = w[i] / total / episodes[i]["n_decisions"]
    p = np.concatenate(out)
    assert p.sum() > 0, "no successful rollout in the collection"
    return p / p.sum()


class DecisionDataset(torch.utils.data.Dataset):


    def __init__(self, pack_dir: Path, codec, contexts: dict, length: int, seed: int):
        self.pack = Pack(pack_dir)
        self.p = decision_probabilities(self.pack.episodes)
        self.cdf = np.cumsum(self.p)
        self.owner = np.repeat(np.arange(len(self.pack.episodes)), [ep["n_decisions"] for ep in self.pack.episodes])
        self.codec = codec
        self.contexts = contexts
        self.length = length
        self.seed = seed
        self._rng = None

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            self._rng = np.random.default_rng([self.seed, 0 if info is None else info.id])
        d = min(int(np.searchsorted(self.cdf, self._rng.random() * self.cdf[-1], side="right")), len(self.p) - 1)
        return decision_sample(self.pack, self.pack.episodes[self.owner[d]], d, self.codec, self.contexts)
