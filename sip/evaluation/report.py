from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BOOTSTRAP = 10_000


def load(path: Path) -> dict[str, dict]:

    lines = (Path(path) / "episodes.jsonl").read_text().splitlines()
    return {r["name"]: r for r in (json.loads(line) for line in lines if line.strip())}


def load_comparable(paths: list[Path]) -> list[dict[str, dict]]:

    runs = [load(path) for path in paths]
    for path, run in zip(paths, runs):
        limits = {}
        for row in run.values():
            if "suite" not in row:
                continue
            suite, steps = row["suite"], row["max_steps"]
            if suite in limits and limits[suite] != steps:
                raise ValueError(f"{path}: mixed max_steps for {suite}: {limits[suite]} and {steps}")
            limits[suite] = steps
        if limits:
            print(f"{path}: max_steps (policy control steps) = {json.dumps(limits, sort_keys=True)}")
    for path, run in zip(paths[1:], runs[1:]):
        for name in runs[0].keys() & run.keys():
            a, b = runs[0][name], run[name]
            if "suite" in a and a["max_steps"] != b["max_steps"]:
                raise ValueError(f"Cannot pair {name}: {paths[0]} has max_steps={a['max_steps']}, "
                                 f"{path} has max_steps={b['max_steps']}. Compare runs with matching budgets.")
    return runs


def binom_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def groups_of(r: dict) -> list[str]:
    out = ["all", r["suite"] if "suite" in r else r["setting"]]
    if "category" in r:
        out.append(f"cat:{r['category']}")
    return out


def summarize(path: Path) -> dict:
    groups = defaultdict(list)
    (episodes,) = load_comparable([path])
    for r in episodes.values():
        for key in groups_of(r):
            groups[key].append(r["success"])
    return {k: (sum(v) / len(v), len(v)) for k, v in sorted(groups.items())}


def paired(a: Path, b: Path) -> dict:
    ea, eb = load_comparable([a, b])
    groups = defaultdict(lambda: [0, 0, 0])
    for name in sorted(set(ea) & set(eb)):
        ra, rb = ea[name], eb[name]
        for key in groups_of(ra):
            g = groups[key]
            g[0] += 1
            g[1] += int(ra["success"] and not rb["success"])
            g[2] += int(rb["success"] and not ra["success"])
    return {key: {"n": n, "b_minus_a_pp": 100.0 * (b_only - a_only) / n, "b_only": b_only, "a_only": a_only,
                  "p": binom_two_sided(min(a_only, b_only), a_only + b_only)}
            for key, (n, a_only, b_only) in sorted(groups.items())}


def table(paths: list[Path]) -> None:

    runs = load_comparable(paths)
    shared = sorted(set.intersection(*(set(r) for r in runs)))
    keys = sorted({k for name in shared for k in groups_of(runs[0][name])})
    print(f"{'group':30s} {'n':>5s} " + " ".join(f"{p.parent.name[:14]:>14s}" for p in paths))
    for key in keys:
        names = [n for n in shared if key in groups_of(runs[0][n])]
        base = 100.0 * sum(runs[0][n]["success"] for n in names) / len(names)
        cells = [f"{base:14.2f}"]
        for r in runs[1:]:
            rate = 100.0 * sum(r[n]["success"] for n in names) / len(names)
            gain = sum(r[n]["success"] and not runs[0][n]["success"] for n in names)
            loss = sum(runs[0][n]["success"] and not r[n]["success"] for n in names)
            star = "*" if binom_two_sided(min(gain, loss), gain + loss) < 0.05 else " "
            cells.append(f"{rate:6.2f} ({rate - base:+5.2f}{star})")
        print(f"{key:30s} {len(names):5d} " + " ".join(cells))


def robotwin(eval_a: Path, eval_b: Path) -> dict:

    from sip.envs.robotwin import EVAL

    a, b = load(eval_a / "robotwin"), load(eval_b / "robotwin")
    assert set(a) == set(b), f"{eval_a} and {eval_b} ran different episodes"
    shared = sorted(a)
    settings = sorted({a[name]["setting"] for name in shared})
    tasks = sorted({a[name]["task"] for name in shared})
    index = {t: i for i, t in enumerate(tasks)}
    n, ka, kb = (np.zeros((len(tasks), len(settings))) for _ in range(3))
    up, down = [0] * len(settings), [0] * len(settings)
    for name in shared:
        t, s = index[a[name]["task"]], settings.index(a[name]["setting"])
        n[t, s] += 1
        ka[t, s] += a[name]["success"]
        kb[t, s] += b[name]["success"]
        up[s] += int(b[name]["success"] and not a[name]["success"])
        down[s] += int(a[name]["success"] and not b[name]["success"])
    assert (n == EVAL["accept"]).all(), (f"every task and setting must have {EVAL['accept']} episodes, "
                                         f"not {sorted(set(n.flat))}")
    draws = np.random.default_rng(0).integers(0, len(tasks), size=(BOOTSTRAP, len(tasks)))

    def rates(k, rows=None):

        if rows is None:
            return 100.0 * k.sum(axis=0) / n.sum(axis=0)
        return 100.0 * k[rows].sum(axis=1) / np.maximum(n[rows].sum(axis=1), 1)

    def interval(values):
        lo, hi = np.percentile(values, [2.5, 97.5])
        return float(lo), float(hi)

    ra, rb = rates(ka), rates(kb)
    boot = rates(kb, draws) - rates(ka, draws)
    return {
        "a": str(eval_a), "b": str(eval_b), "episodes": len(shared), "tasks": len(tasks),
        "rates": {"a": dict(zip(settings, ra.tolist())), "b": dict(zip(settings, rb.tolist())),
                  "a_mean": float(ra.mean()), "b_mean": float(rb.mean())},
        "primary": {"pp": float(rb.mean() - ra.mean()), "ci": interval(boot.mean(axis=1)), "up": sum(up), "down": sum(down),
                    "p_mcnemar": binom_two_sided(min(sum(up), sum(down)), sum(up) + sum(down))},
        "by_setting": {s: {"pp": float(rb[i] - ra[i]), "ci": interval(boot[:, i]), "up": up[i], "down": down[i],
                           "p_mcnemar": binom_two_sided(min(up[i], down[i]), up[i] + down[i])}
                       for i, s in enumerate(settings)},
        "by_task": {t: {"a": float(100.0 * ka[i].sum() / n[i].sum()), "b": float(100.0 * kb[i].sum() / n[i].sum()),
                        "pp": float(100.0 * (kb[i].sum() - ka[i].sum()) / n[i].sum()), "n": int(n[i].sum())}
                    for i, t in enumerate(tasks)},
    }


def main():
    if sys.argv[1] == "table":
        table([Path(p) for p in sys.argv[2:]])
        return
    if sys.argv[1] == "robotwin":
        report = robotwin(Path(sys.argv[2]), Path(sys.argv[3]))
        if len(sys.argv) > 4:
            Path(sys.argv[4]).write_text(json.dumps(report, indent=1))
        rates, p = report["rates"], report["primary"]
        print(f"{report['episodes']} paired episodes over {report['tasks']} tasks\n"
              f"a      {rates['a_mean']:.2f}  {rates['a']}\n"
              f"b      {rates['b_mean']:.2f}  {rates['b']}\n"
              f"b - a  {p['pp']:+.2f}  95% CI [{p['ci'][0]:+.2f}, {p['ci'][1]:+.2f}], {p['up']} up / {p['down']} down, "
              f"McNemar p {p['p_mcnemar']:.3g}")
        return
    paths = [Path(p) for p in sys.argv[1:]]
    if len(paths) == 1:
        for key, (rate, n) in summarize(paths[0]).items():
            print(f"{key:40s} {100 * rate:6.2f}%  (n={n})")
    else:
        for key, row in paired(paths[0], paths[1]).items():
            print(f"{key:40s} n={row['n']:5d}  {row['b_minus_a_pp']:+6.2f}pp  "
                  f"(+{row['b_only']}/-{row['a_only']}, p={row['p']:.3g})")


if __name__ == "__main__":
    main()
