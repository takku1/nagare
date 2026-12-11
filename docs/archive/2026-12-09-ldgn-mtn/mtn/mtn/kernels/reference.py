"""Stochastic kernels: validation + deterministic special case."""
from __future__ import annotations

import math
from typing import Callable, Hashable


def validate_stochastic(matrix: list[list[float]], tol: float = 1e-9) -> None:
    """Each row must sum to 1 (non-negative, finite entries)."""
    for i, row in enumerate(matrix):
        for w in row:
            if not math.isfinite(w) or w < 0:
                raise ValueError(f"negative/non-finite kernel entry row {i}: {w}")
        if not math.isclose(sum(row), 1.0, abs_tol=tol):
            raise ValueError(f"row {i} not stochastic: sums to {sum(row)}")


def substochastic_deficit(matrix: list[list[float]]) -> list[float]:
    """Per-row mass deficit 1 - row_sum (>= 0). Used for cemetery accounting."""
    deficits = []
    for row in matrix:
        if any(w < 0 for w in row):
            raise ValueError("negative kernel entry")
        deficits.append(1.0 - sum(row))
    return deficits


def deterministic_kernel(domain: list[Hashable], fn: Callable[[Hashable], Hashable]):
    """K(s, A) = 1[F(s) in A] represented as an index map domain -> codomain value."""
    codomain = [fn(s) for s in domain]
    return domain, codomain
