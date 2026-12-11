"""G4: fixed-basis contextual lens — train coefficients on final NLL.

fθ(s,x) = sum_k α_k · m_k(s), m_k = exp(-||e(s)-c_k||^2 / 2σ^2).
Only α is learned. Pure-python gradient descent on -log p_target.
"""
from __future__ import annotations

import math

from mtn.lenses.fixed import tilt
from mtn.measures.finite import FiniteMeasure


def gaussian_basis(s: float, center: float, width: float) -> float:
    return math.exp(-((s - center) ** 2) / (2 * width * width))


def train_lens(episodes, lr=0.5, steps=200, temperature=1.0):
    """episodes: list of (mu, feats, target). feats[s] = [m_1(s), ...]."""
    n_basis = len(next(iter(episodes[0][1].values())))
    alphas = [0.0] * n_basis
    for _ in range(steps):
        grad = [0.0] * n_basis
        for mu, feats, target in episodes:
            scores = {s: sum(a * f for a, f in zip(alphas, feats[s])) for s in mu.weights}
            out = tilt(mu, scores, temperature)
            for k in range(n_basis):
                expect = math.fsum(prob * feats[s][k] for s, prob in out.weights.items())
                grad[k] += (expect - feats[target][k]) / (temperature * len(episodes))
        for k in range(n_basis):
            alphas[k] -= lr * grad[k]
    return alphas


def apply_lens(mu: FiniteMeasure, feats: dict, alphas, temperature=1.0):
    scores = {s: sum(a * f for a, f in zip(alphas, feats[s])) for s in mu.weights}
    return tilt(mu, scores, temperature)
