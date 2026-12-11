"""Stable exponential tilting with explicit zero-support failure.

μ' ∝ μ · exp(f / T) via log-sum-exp. Zero mass stays zero; all-zero
support raises ZeroSupportError (never a uniform reset).
"""
from __future__ import annotations

import math
from typing import Hashable

from mtn.measures.finite import FiniteMeasure, ZeroSupportError


def tilt(measure: FiniteMeasure, scores: dict[Hashable, float], temperature: float = 1.0) -> FiniteMeasure:
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be > 0 finite, got {temperature!r}")
    if not measure.weights:
        raise ZeroSupportError("tilt over empty support")
    logs: dict[Hashable, float] = {}
    for s, w in measure.weights.items():
        if s not in scores:
            raise ValueError(f"missing score for state {s!r}")
        if not math.isfinite(scores[s]):
            raise ValueError(f"non-finite score for {s!r}")
        logs[s] = math.log(w) + scores[s] / temperature
    mx = max(logs.values())
    exps = {s: math.exp(v - mx) for s, v in logs.items()}
    z = math.fsum(exps.values())
    if z <= 0 or not math.isfinite(z):
        raise ZeroSupportError("tilt normaliser Z is zero/non-finite")
    return FiniteMeasure({s: e / z for s, e in exps.items()})
