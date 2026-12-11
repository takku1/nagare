"""Structural lower bounds (rev11 Section 2.4: S5, S11, S13, S20). Phase 11.1.

Domain: Z[in0..in3] with total degree. deg(f+-g) <= max, deg(fg) <= sum, deg 0 = 0.
Polynomials are in the canonical form of ``uca.reference`` (sorted tuple of (exponents, coeff));
``from_dict`` converts a synth-style dict. Nothing here imports synth.

Every bound returns a number of operations that any derivation of ``g`` from the leaf set ``M``
must contain. ``M`` is the state's available values: the inputs in the initial state, or any
set of intermediate values. A bound is used for pruning only after its layer-B test
(tests/contracts/bounds/) shows it never exceeds the reference optimum.

Bounds:
* ``mul_tree(g, M)``      multiplications under tree cost:   max(0, ceil(d/m) - 1)
* ``mul_sl(g, M)``        multiplications under straight-line cost: max(0, ceil(log2(d/m)))
* ``additive(g, M)``      additions/subtractions: 1 if g provably needs one, else 0
* ``tree(g, M)``          operations under tree cost: mul_tree + additive (disjoint operation
                          sets, so the sum is admissible, S13)
* ``straight_line(g, M)`` operations under straight-line cost: mul_sl + additive
* ``depth(g, m_leaf)``    tree depth needed when leaves have degree <= m_leaf
* ``ops_gain(g, M, K)``  total operations when a loaded procedure has degree gain K > 1 (S11);
                          K = inf (an unverified procedure) gives 0, disabling degree pruning

Proof sketches (each has an exhaustive layer-B test):
* A tree with a multiplications has degree <= m*(a+1): an addition keeps the larger side's bound,
  a multiplication adds the two sides' bounds m(a_l+1) + m(a_r+1) = m(a+1).
* Under straight-line cost each multiplication at most doubles the largest degree present.
* Products of coefficient-1 monomials are coefficient-1 monomials, so if every leaf is one and
  g is not, some addition or subtraction occurs (this also covers g = 0).
"""
from __future__ import annotations

import math

INF = float("inf")


def from_dict(p: dict):
    return tuple(sorted((m, c) for m, c in p.items() if c))


def deg(p) -> int:
    return max((sum(m) for m, _ in p), default=0)


def is_unit_monomial(p) -> bool:
    """A single term with coefficient +1 (what products of inputs give)."""
    return len(p) == 1 and p[0][1] == 1


def _m(M) -> int:
    return max((deg(v) for v in M), default=0)


def mul_tree(g, M) -> int:
    """Multiplications any tree for g over leaves M needs (base operations, K = 1)."""
    if g in M:
        return 0
    d, m = deg(g), _m(M)
    if m == 0:
        return 0
    return max(0, math.ceil(d / m) - 1)


def mul_sl(g, M) -> int:
    """Multiplications any straight-line program for g over M needs (K = 1): each one at most
    doubles the largest degree present."""
    if g in M:
        return 0
    d, m = deg(g), _m(M)
    if m == 0 or d <= m:
        return 0
    return math.ceil(math.log2(d / m) - 1e-12)


def ops_gain(g, M, K: float, straight: bool = False) -> int:
    """Total operations when some loaded operation may have degree gain K > 1 (S11): its output
    degree is at most K times the sum of its input degrees. Then a tree with n operations has degree
    <= m*(n+1)*K**n, and a straight-line program <= m*(2K)**n. K = inf: nothing is known, 0."""
    if g in M or K == INF:
        return 0
    d, m = deg(g), _m(M)
    if m == 0 or d <= m:
        return 0
    n = 0
    while (m * (2 * K) ** n if straight else m * (n + 1) * K ** n) < d:
        n += 1
    return n


def additive(g, M) -> int:
    """1 if every leaf is a coefficient-1 monomial and g is not one (then some + or - occurs)."""
    if g in M:
        return 0
    if M and all(is_unit_monomial(v) for v in M) and not is_unit_monomial(g):
        return 1
    return 0


def tree(g, M, K: float = 1) -> int:
    """Operations under tree cost. With K = 1, multiplications and additions are disjoint sets of
    operations, so their bounds add (S13). With K > 1 the gain bound counts all operations, so it
    overlaps the additive bound and they combine by max."""
    if K == 1:
        return mul_tree(g, M) + additive(g, M)
    return max(ops_gain(g, M, K), additive(g, M))


def straight_line(g, M, K: float = 1) -> int:
    if K == 1:
        return mul_sl(g, M) + additive(g, M)
    return max(ops_gain(g, M, K, straight=True), additive(g, M))


def depth(d: int, m_leaf: int) -> int:
    """Least tree depth whose degree can reach d when every leaf has degree <= m_leaf:
    degree at depth t is at most m_leaf * 2**t."""
    if d <= m_leaf or m_leaf <= 0:
        return 0
    return math.ceil(math.log2(d / m_leaf) - 1e-12)


def compose_max(*bounds) -> float:
    """Always admissible when each part is (S13)."""
    return max(bounds, default=0)


def compose_sum(*parts) -> float:
    """Admissible only when the parts bound disjoint sets of ledger events (S13). Each part is a
    (value, event_set_name) pair; overlapping names are refused rather than silently summed."""
    names = [n for _, n in parts]
    if len(set(names)) != len(names):
        raise ValueError(f"bounds over overlapping event sets cannot be summed: {names}")
    return sum(v for v, _ in parts)
