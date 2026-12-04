from __future__ import annotations

import argparse
from pathlib import Path

import torch


class Contexts(dict):


    def __getitem__(self, instruction):
        value = super().__getitem__(instruction)
        if not isinstance(value[0], tuple):
            return value
        out = []
        for context, mask, length in value:
            pad = torch.zeros((length - context.shape[0], *context.shape[1:]), dtype=context.dtype)
            out += [torch.cat([context, pad]), mask]
        return tuple(out)


def trim(*pairs: torch.Tensor) -> tuple:

    out = []
    for context, mask in zip(pairs[::2], pairs[1::2]):
        rows = context.flatten(1).abs().amax(dim=1) > 0
        n = int(rows.nonzero().max()) + 1 if rows.any() else 0
        assert not context[n:].any(), "an encoder output with nonzero padding cannot be trimmed"
        out.append((context[:n].clone(), mask, int(context.shape[0])))
    return tuple(out)


def load(path: Path) -> Contexts:
    return Contexts(torch.load(path)) if path.exists() else Contexts()


def update(model: str, instructions: list[str], path: Path, trimmed: bool = False) -> None:

    from sip.models import backend

    cache = load(path)
    todo = sorted({s for s in instructions if s not in cache})
    print(f"{len(cache)} cached, {len(todo)} to encode", flush=True)
    if not todo:
        return
    encoded = backend(model).encode_instructions(todo)
    if trimmed:
        encoded = {k: trim(*v) for k, v in encoded.items()}
    cache.update(encoded)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(dict.items(cache)), tmp)
    tmp.replace(path)
    print(f"saved {len(cache)} contexts to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--instructions-file", type=Path, required=True, help="one instruction per line")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    instructions = [line for line in args.instructions_file.read_text().splitlines() if line.strip()]
    update(args.model, instructions, args.out, trimmed=True)


if __name__ == "__main__":
    main()
