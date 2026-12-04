from __future__ import annotations

import contextlib
import math

import torch
from torch import nn

TARGETS = (
    "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
    "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o",
    "ffn.0", "ffn.2",
)
RANK, ALPHA = 32, 32.0


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.enabled = True
        device = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return self.base(x)
        delta = (x @ self.lora_a.to(x.dtype).t()) @ self.lora_b.to(x.dtype).t()
        return self.base(x) + delta * self.scale


def inject(model) -> None:

    for block in model.world_blocks:
        for target in model.lora_targets:
            parent_name, attr = target.rsplit(".", 1)
            parent = block.get_submodule(parent_name)
            if attr.isdigit():
                parent[int(attr)] = LoRALinear(parent[int(attr)], RANK, ALPHA)
            else:
                setattr(parent, attr, LoRALinear(getattr(parent, attr), RANK, ALPHA))


def parameters(model) -> dict[str, nn.Parameter]:

    return {name: p for name, p in model.named_parameters() if ".lora_" in name}


@contextlib.contextmanager
def frozen(model):

    modules = [m for block in model.world_blocks for m in block.modules() if isinstance(m, LoRALinear)]
    for m in modules:
        m.enabled = False
    try:
        yield
    finally:
        for m in modules:
            m.enabled = True


def save(model, path, meta: dict) -> None:
    state = {name: p.detach().cpu() for name, p in parameters(model).items()}
    torch.save({"lora": state, "meta": {**meta, "rank": RANK, "alpha": ALPHA}}, path)


def load(model, path) -> dict:

    from sip.models import recorded

    payload = torch.load(path, map_location="cpu")
    meta = payload["meta"]
    owner = recorded(meta.get("model", "fastwam"))
    assert owner == model.wam, f"{path} holds adapters of {owner}, not of {model.wam}"
    assert meta.get("sites", ["generation"]) == ["generation"], f"{path} is not a SIP checkpoint: adapters at {meta['sites']}"
    assert (meta["rank"], meta["alpha"]) == (RANK, ALPHA), f"{path}: rank {meta['rank']}, alpha {meta['alpha']}"
    inject(model)
    params = parameters(model)
    assert set(params) == set(payload["lora"]), f"{path} does not match the injected adapters"
    with torch.no_grad():
        for name, value in payload["lora"].items():
            params[name].copy_(value)
    return meta
