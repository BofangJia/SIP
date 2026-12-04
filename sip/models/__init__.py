from __future__ import annotations

import importlib

BENCHES = {"libero": ("fastwam", "easywam", "glance"), "robotwin": ("flowwam", "openwam", "longwam", "internw0")}
BACKENDS = tuple(name for names in BENCHES.values() for name in names)


def backend(name: str):
    bench = next(b for b, names in BENCHES.items() if name in names)
    return importlib.import_module(f"sip.models.{bench}.{name}")


def recorded(name: str) -> str:

    return name.removesuffix("_robotwin")
