"""Procedural multi-step workloads (1.5). Deterministic per seed."""
from __future__ import annotations

import random

OPS = ["mod", "local_map", "coupled_parity"]


def generate(seed: int, length: int = 8, break_freq: float = 0.25) -> list[str]:
    rng = random.Random(seed)
    ops = []
    for _ in range(length):
        if rng.random() < break_freq:
            ops.append("coupled_parity")
        else:
            ops.append(rng.choice(["mod", "local_map"]))
    return ops


def visibility_window(ops: list[str], regime: str, window: int = 2) -> str:
    """Returns what the selector may see at step 0: full | partial | online."""
    if regime == "full":
        return repr(ops)
    if regime == "partial":
        return repr(ops[:window])
    if regime == "online":
        return repr(ops[:1])
    raise ValueError(regime)
