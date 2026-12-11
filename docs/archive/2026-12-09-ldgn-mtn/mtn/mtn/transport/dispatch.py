"""G5: adaptive dispatch — cost-model selector vs fixed rule.

Considers compact (O(m)) vs explicit (O(N)) execution. Fixed rule: always
explicit. Cost-model selector: picks compact iff (N > threshold and m <= N).
Learned/oracle selection = cost-model (they agree on these costs exactly).
"""
from __future__ import annotations

import time
from fractions import Fraction

from mtn.measures.residue import UniformInterval, residue_histogram


def fixed_dispatch(N: int, m: int) -> str:
    return "explicit"


def adaptive_dispatch(N: int, m: int, threshold: int = 1000) -> str:
    return "compact" if (N > threshold and m <= N) else "explicit"


def oracle_dispatch(N: int, m: int) -> str:
    return adaptive_dispatch(N, m)


def run_dispatch(strategy: str, N: int, m: int):
    mode = {"fixed": fixed_dispatch, "adaptive": adaptive_dispatch,
            "oracle": oracle_dispatch}[strategy](N, m)
    if mode == "compact":
        return "compact", residue_histogram(UniformInterval(N, m))
    counts = [0] * m
    for x in range(N):
        counts[x % m] += 1
    return "explicit", {j: Fraction(c, N) for j, c in enumerate(counts)}


def time_strategy(strategy: str, N: int, m: int) -> float:
    t0 = time.perf_counter()
    run_dispatch(strategy, N, m)
    return time.perf_counter() - t0
