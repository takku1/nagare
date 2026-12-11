"""Exact conversions between compatible representations (G0 scope)."""
from __future__ import annotations

from fractions import Fraction

from mtn.measures.factorized import FactorizedMeasure
from mtn.measures.finite import FiniteMeasure
from mtn.measures.residue import UniformInterval, residue_histogram


def residue_to_finite(iv: UniformInterval) -> FiniteMeasure:
    return FiniteMeasure({j: float(p) for j, p in residue_histogram(iv).items()})


def finite_to_residue_hist(weights: dict[int, Fraction]) -> dict[int, Fraction]:
    """Finite histogram on 0..m-1 interpreted as residue histogram."""
    total = sum(weights.values())
    return {j: w / total for j, w in weights.items()}


def factorized_to_finite(fm: FactorizedMeasure) -> FiniteMeasure:
    return FiniteMeasure({k: float(v) for k, v in fm.joint().items()})


def finite_to_factorized(weights: dict[tuple, Fraction], coords: list) -> FactorizedMeasure:
    """Exact only if joint factors (checked by reconstruction)."""
    marginals = {}
    for i, c in enumerate(coords):
        m: dict = {}
        for key, p in weights.items():
            m[key[i]] = m.get(key[i], Fraction(0)) + p
        marginals[c] = m
    fm = FactorizedMeasure(marginals)
    if fm.joint() != dict(weights):
        raise ValueError("joint does not factor: exact conversion impossible")
    return fm
