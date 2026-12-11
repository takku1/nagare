"""Explicit finite weighted measures (G0 reference).

Weights stored as floats in log-space NOT required here; this is the exact
small-support reference. Mass loss is never silently discarded.
"""
from __future__ import annotations

import math
from typing import Hashable


class ZeroSupportError(ValueError):
    """Raised when a normalised operation would be over zero mass."""


class FiniteMeasure:
    def __init__(self, weights: dict[Hashable, float]):
        clean = {s: float(w) for s, w in weights.items() if w != 0.0}
        for s, w in clean.items():
            if not math.isfinite(w) or w < 0:
                raise ValueError(f"negative/non-finite weight on {s!r}: {w}")
        self.weights: dict[Hashable, float] = clean

    def mass(self) -> float:
        return math.fsum(self.weights.values())

    def support(self) -> frozenset:
        return frozenset(self.weights)

    def normalised(self) -> "FiniteMeasure":
        m = self.mass()
        if m <= 0 or not math.isfinite(m):
            raise ZeroSupportError(f"zero-support normalisation (mass={m})")
        return FiniteMeasure({s: w / m for s, w in self.weights.items()})

    def __repr__(self) -> str:  # pragma: no cover - debug
        return f"FiniteMeasure({self.weights!r})"
