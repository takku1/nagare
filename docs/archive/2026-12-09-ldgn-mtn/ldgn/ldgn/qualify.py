"""Paired bootstrap statistics and qualification checks for LDGN 2.1."""

from __future__ import annotations

from typing import List, Tuple
import numpy as np


def paired_bootstrap_ci(
    a_scores: List[float],
    b_scores: List[float],
    n_draws: int = 20_000,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Return (mean_diff, ci_low, ci_high) for paired difference (a - b)."""
    a = np.asarray(a_scores, dtype=np.float64)
    b = np.asarray(b_scores, dtype=np.float64)
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_draws, n))
    boot_means = diff[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return float(diff.mean()), float(ci_low), float(ci_high)
