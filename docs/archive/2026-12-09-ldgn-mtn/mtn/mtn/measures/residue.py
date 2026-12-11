"""E1 compact descriptor: uniform on {0..N-1} -> residue histogram mod m.

Closed form uses exact rational arithmetic (Fraction). The enumerative
oracle lives in tests (brute force) — never here.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class UniformInterval:
    N: int
    m: int

    def __post_init__(self):
        if not isinstance(self.N, int) or self.N < 1:
            raise ValueError(f"N must be >= 1, got {self.N!r}")
        if not isinstance(self.m, int) or self.m < 2:
            raise ValueError(f"m must be >= 2, got {self.m!r}")

    @property
    def q(self) -> int:
        return self.N // self.m

    @property
    def r(self) -> int:
        return self.N % self.m


def residue_histogram(iv: UniformInterval) -> dict[int, Fraction]:
    """P(Y=j) = (q + 1[j<r]) / N. Exact rational, sums to 1."""
    q, r, N = iv.q, iv.r, iv.N
    return {j: Fraction(q + (1 if j < r else 0), N) for j in range(iv.m)}
