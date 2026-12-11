"""Power and gate arithmetic for the DFO confirmation protocol (spec §05). NumPy + SciPy only."""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_t_power(n: int, effect: float, sd: float, alpha: float = 0.05) -> float:
    """Two-sided paired t-test power to reject zero at true mean `effect`, paired SD `sd` (noncentral t)."""
    df = n - 1
    nc = effect / sd * np.sqrt(n)
    tc = stats.t.ppf(1 - alpha / 2, df)
    return float(stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))


def smallest_n(effect: float, sd: float, power: float = 0.80, n_min: int = 10, n_max: int = 1000) -> int:
    for n in range(n_min, n_max + 1):
        if paired_t_power(n, effect, sd) >= power:
            return n
    raise ValueError("n_max too small")


def joint_power(n: int, effect: float, sd: float, threshold: float = 0.05, sims: int = 200_000, seed: int = 0) -> float:
    """P(mean >= threshold AND lower two-sided 95% CI > 0) for normal paired differences (seeded simulation)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(effect, sd, size=(sims, n))
    mu = x.mean(1)
    se = x.std(1, ddof=1) / np.sqrt(n)
    lo = mu - stats.t.ppf(0.975, n - 1) * se
    return float(((mu >= threshold) & (lo > 0)).mean())


def gate_pass(diffs, threshold: float = 0.05):
    """Claim A joint gate on paired seed-level differences: mean >= threshold and lower 95% CI > 0."""
    x = np.asarray(diffs, float)
    n = len(x)
    mu = x.mean()
    half = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return bool(mu >= threshold and mu - half > 0), (mu, mu - half, mu + half)
