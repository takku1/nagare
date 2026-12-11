"""E1 composition: repeated residue maps + affine-on-Zn coset shrink.

Residue-of-residue stays compact (descriptor arithmetic). Affine maps on
Zn shrink a uniform descriptor to the image coset when gcd(a,n) != 1;
repeated maps must respect the subgroup or closure is lost.
"""
from __future__ import annotations

import math
from fractions import Fraction

from mtn.measures.residue import UniformInterval, residue_histogram
from mtn.transport.compact import query_residue


def compose_residues(N: int, m1: int, m2: int) -> dict[int, Fraction]:
    """X uniform on {0..N-1}, Y = X mod m1, Z = Y mod m2. Exact via counts."""
    counts = [0] * m2
    for y in range(q_count(N, m1)):
        pass  # placeholder replaced below
    return _compose(N, m1, m2)


def _compose(N: int, m1: int, m2: int) -> dict[int, Fraction]:
    # Enumerate Y-distribution weights exactly then fold mod m2 (small m only).
    h1 = residue_histogram(UniformInterval(N, m1))
    out = {j: Fraction(0) for j in range(m2)}
    for y, p in h1.items():
        out[y % m2] += p
    return out


def q_count(N: int, m: int) -> int:
    return (N + m - 1) // m


def affine_uniform_coset(n: int, a: int, b: int) -> dict[int, Fraction]:
    """Y = aX+b mod n, X uniform on Zn -> uniform on image coset (exact)."""
    g = math.gcd(a, n)
    # Image = {b + g*k : k in Z_{n/g}} (coset size n/g), uniform.
    size = n // g
    return { (b + g * k) % n: Fraction(1, size) for k in range(size) }
