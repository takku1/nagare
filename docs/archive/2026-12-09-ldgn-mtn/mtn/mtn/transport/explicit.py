"""Explicit transport, aggregation, pushforward, marginalization."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Hashable

from mtn.measures.finite import FiniteMeasure, ZeroSupportError


def transport(measure: FiniteMeasure, matrix: list[list[float]], codomain: list[Hashable]) -> FiniteMeasure:
    """ν_j = Σ_i μ_i K_ij. Mass preserved iff K stochastic."""
    if len(matrix) != len(measure.weights):
        raise ValueError("kernel rows must match support size")
    if any(len(row) != len(codomain) for row in matrix):
        raise ValueError("kernel cols must match codomain size")
    weights: dict[Hashable, float] = defaultdict(float)
    for (s, w), row in zip(measure.weights.items(), matrix):
        for p, t in zip(row, codomain):
            weights[t] += w * p
    return FiniteMeasure(dict(weights))


def aggregate_by_state(measure: FiniteMeasure) -> FiniteMeasure:
    """Sum contributions to identical outcomes (distribution fidelity)."""
    out: dict[Hashable, float] = defaultdict(float)
    for s, w in measure.weights.items():
        out[s] += w
    return FiniteMeasure(dict(out))


def pushforward(measure: FiniteMeasure, fn) -> FiniteMeasure:
    out: dict[Hashable, float] = defaultdict(float)
    for s, w in measure.weights.items():
        out[fn(s)] += w
    return FiniteMeasure(dict(out))


def marginalize(measure: FiniteMeasure, states: list, key) -> FiniteMeasure:
    out: dict[Hashable, float] = defaultdict(float)
    for s, w in measure.weights.items():
        out[key(s)] += w
    return FiniteMeasure(dict(out))


def prune(measure: FiniteMeasure, keep: set) -> tuple[FiniteMeasure, float]:
    """Remove states outside keep; returns (kept, pruned mass δ before renorm)."""
    kept = {s: w for s, w in measure.weights.items() if s in keep}
    delta = math.fsum(w for s, w in measure.weights.items() if s not in keep)
    return FiniteMeasure(kept), delta
