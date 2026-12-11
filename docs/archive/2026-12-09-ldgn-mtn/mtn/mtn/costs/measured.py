"""Measured cost model (1.5). Synthetic unit costs kept as diagnostics."""
from __future__ import annotations

import time
from fractions import Fraction

from mtn.measures.residue import UniformInterval, residue_histogram


def measure_convert_residue_to_finite(N: int, m: int, reps: int = 3) -> float:
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        residue_histogram(UniformInterval(N, m))
        best = min(best, time.perf_counter() - t0)
    return best


def measure_enum_residue(N: int, m: int, reps: int = 1) -> float:
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        counts = [0] * m
        for x in range(N):
            counts[x % m] += 1
        best = min(best, time.perf_counter() - t0)
    return best


SYNTHETIC = {"stay_compact": 1, "stay_explicit": 10, "convert": 10}


def regret(cost: float, oracle_cost: float) -> float:
    if oracle_cost <= 0:
        raise ValueError("oracle cost must be positive")
    return (cost - oracle_cost) / oracle_cost
