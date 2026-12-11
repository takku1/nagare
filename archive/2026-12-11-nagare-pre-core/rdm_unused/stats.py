"""Statistics and gate functions for Nagare (inherited from UCA rev15 analysis15, fixture-tested).

Every gate or replication decision is computed by these functions from rows; each is unit-tested against
fixtures with known outcomes, including one that must fail (tests/test_analysis15.py).
"""
from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as Fn


# -- statistics (§12) -------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def seed_reliability(vals, thr):
    k = sum(v >= thr for v in vals)
    return k / len(vals), wilson(k, len(vals))


def passes_threshold(vals, x, rel=0.9):
    """§10: '>= x' means mean >= x AND seed reliability >= rel at x."""
    return (sum(vals) / len(vals) >= x) and (seed_reliability(vals, x)[0] >= rel)


def bootstrap_ci(diffs, level=0.95, B=10000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    lo = means[int((1 - level) / 2 * B)]
    hi = means[min(B - 1, int((1 + level) / 2 * B))]
    return lo, hi


def paired_ci(a, b, **kw):
    """CI of the mean paired difference a - b (pairs by seed)."""
    assert len(a) == len(b)
    return bootstrap_ci([x - y for x, y in zip(a, b)], **kw)


def tost(a, b, margin, alpha=0.05, **kw):
    """Equivalence within +-margin: the (1 - 2 alpha) CI of the paired difference lies inside the margin."""
    lo, hi = paired_ci(a, b, level=1 - 2 * alpha, **kw)
    return (-margin < lo) and (hi < margin), (lo, hi)


def advantage(a, b, delta, **kw):
    """H3e-style: CI lower bound of (a - b) > 0 and mean difference >= delta."""
    lo, hi = paired_ci(a, b, **kw)
    d = sum(x - y for x, y in zip(a, b)) / len(a)
    return (lo > 0) and (d >= delta), (lo, hi, d)


def noninferior(a, b, margin, alpha=0.05, **kw):
    """One-sided non-inferiority: the lower (1 - alpha) bound of mean(a - b) is above -margin."""
    lo, _ = paired_ci(a, b, level=1 - 2 * alpha, **kw)    # the lower end of a two-sided 1-2a CI = one-sided 1-a bound
    return lo > -margin, lo


def h3e_verdict(gx, best, delta, **kw):
    adv, _ = advantage(gx, best, delta, **kw)
    if adv:
        return "advantage"
    eq, _ = tost(gx, best, delta, **kw)
    return "equivalence" if eq else "inconclusive"


def replicates(new_vals, ref, tol=0.05):
    """§16 Stage 1b.0: a finding replicates if the new mean is within tol of the reference value."""
    return abs(sum(new_vals) / len(new_vals) - ref) <= tol


def floor_claim(vals, floor, margin, **kw):
    """§12: 'at or below floor' needs the upper 95% bound <= floor + margin."""
    lo, hi = bootstrap_ci(list(vals), **kw)
    return hi <= floor + margin


def capacity_score(pc):
    """§10.1 H3e: mean pair-correct over the grid; pc maps (N, P) -> pair-correct, N in {8, 16}, P in {2, 4, 6, 8}."""
    keys = [(n, p) for n in (8, 16) for p in (2, 4, 6, 8)]
    missing = [k for k in keys if k not in pc]
    assert not missing, f"capacity grid incomplete: {missing}"
    return sum(pc[k] for k in keys) / len(keys)
