"""G1: finite differentiable rollout — analytic gradient of tilt log-probs.

∂ log μ'(s)/∂θ = (∂f(s)/∂θ - E_μ'[∂f/∂θ]) / T   (ν fixed wrt θ).
Matches finite differences on tiny supports (smooth case only).
"""
from __future__ import annotations

import math

from mtn.measures.finite import FiniteMeasure
from mtn.lenses.fixed import tilt


def tilt_log_grad(mu: FiniteMeasure, scores: dict, dfdtheta: dict, temperature=1.0) -> dict:
    out = tilt(mu, scores, temperature)
    expect = math.fsum(p * dfdtheta[s] for s, p in out.weights.items())
    return {s: (dfdtheta[s] - expect) / temperature for s in out.weights}


def finite_difference(mu: FiniteMeasure, scores: dict, state, dfdtheta: dict | None = None, eps=1e-6, temperature=1.0) -> float:
    """d log μ'(state)/dθ via central differences on the score path.

    Scores move as score(s) + eps*dfdtheta(s); with dfdtheta=None this is
    the raw d log μ'/d score(s) probe.
    """
    df = dfdtheta or {s: (1.0 if s == state else 0.0) for s in scores}
    up = {s: scores[s] + df[s] * eps for s in scores}
    dn = {s: scores[s] - df[s] * eps for s in scores}
    pu = tilt(mu, up, temperature).weights[state]
    pd = tilt(mu, dn, temperature).weights[state]
    return (math.log(pu) - math.log(pd)) / (2 * eps)
