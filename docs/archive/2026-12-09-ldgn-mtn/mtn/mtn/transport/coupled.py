"""Coupled transforms: parity constraint creates dependence.

Independent factorized input + parity (a XOR b = 1) output: exact dependent
joint via enumeration, reported with fallback frequency + error certificate.
"""
from __future__ import annotations

from fractions import Fraction

from mtn.measures.factorized import FactorizedMeasure


def parity_coupled(fm: FactorizedMeasure) -> dict[tuple, Fraction]:
    """Joint over (a, b) conditioned on a XOR b == 1 (exact, enumerated)."""
    joint = fm.joint()
    denom = sum(p for (a, b), p in joint.items() if a ^ b == 1)
    if denom == 0:
        raise ValueError("parity constraint has zero mass")
    return {(a, b): p / denom for (a, b), p in joint.items() if a ^ b == 1}


def coupled_error_certificate(before: Fraction, after: Fraction) -> dict:
    return {"exact": True, "tv_before_after": float(abs(before - after)),
            "fallback": "enumeration"}


def coupled_to_finite(joint: dict[tuple, Fraction]):
    from mtn.measures.finite import FiniteMeasure
    return FiniteMeasure({k: float(v) for k, v in joint.items()})
