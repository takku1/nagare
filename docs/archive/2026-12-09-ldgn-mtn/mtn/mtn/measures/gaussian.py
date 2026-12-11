"""E2: Gaussian affine transport Y = A X + b, X ~ N(m, S) -> N(Am+b, A S A^T).

2-D implementation (closed form). Linear exponential tilting shifts mean by
S v / T and preserves covariance. No neural/learned parts.
"""
from __future__ import annotations

import math


def gaussian_affine_transport(mean, cov, A, b):
    """mean: (m1,m2), cov/A: 2x2, b: (b1,b2). Returns (new_mean, new_cov)."""
    (m1, m2), ((s11, s12), (s21, s22)) = mean, cov
    ((a11, a12), (a21, a22)), (b1, b2) = A, b
    nm = (a11 * m1 + a12 * m2 + b1, a21 * m1 + a22 * m2 + b2)
    nc = (
        (a11 * (a11 * s11 + a12 * s21) + a12 * (a11 * s12 + a12 * s22),
         a11 * (a21 * s11 + a22 * s21) + a12 * (a21 * s12 + a22 * s22)),
        (a21 * (a11 * s11 + a12 * s21) + a22 * (a11 * s12 + a12 * s22),
         a21 * (a21 * s11 + a22 * s21) + a22 * (a21 * s12 + a22 * s22)),
    )
    return nm, nc


def gaussian_tilt_linear(mean, cov, v, temperature=1.0):
    """exp(v·x / T) tilt: mean += S v / T, cov unchanged."""
    (m1, m2), ((s11, s12), (s21, s22)) = mean, cov
    v1, v2 = v
    return (m1 + (s11 * v1 + s12 * v2) / temperature,
            m2 + (s21 * v1 + s22 * v2) / temperature), cov
