"""Compact transport: E1 interval -> residue histogram (closed form)."""
from __future__ import annotations

from fractions import Fraction

from mtn.measures.residue import UniformInterval, residue_histogram


def compact_residue(iv: UniformInterval) -> dict[int, Fraction]:
    return residue_histogram(iv)


def query_residue(iv: UniformInterval, j: int) -> Fraction:
    """O(1) residue query without materializing the histogram."""
    if not 0 <= j < iv.m:
        raise ValueError(f"residue {j} out of range [0,{iv.m})")
    return Fraction(iv.q + (1 if j < iv.r else 0), iv.N)
