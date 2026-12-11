"""Sparse factor / factor-graph representation (1.5 candidate).

Stores a factor table only over observed assignments (sparse), avoiding
materialization of the full 2^n joint. Parity-coupled support: factors
{f(a), f(b), f_parity(a,b)} — query via product, no full enumeration.
"""
from __future__ import annotations

from fractions import Fraction


class SparseFactor:
    def __init__(self, variables: list[str], factors: list[dict]):
        self.variables = variables
        self.factors = factors  # each: {"scope": [...], "table": {tuple: Fraction}}

    def query(self, assignment: dict) -> Fraction:
        p = Fraction(1, 1)
        for f in self.factors:
            key = tuple(assignment[v] for v in f["scope"])
            p *= f["table"][key]
        return p

    def support_size(self) -> int:
        return sum(len(f["table"]) for f in self.factors)


def parity_sparse() -> SparseFactor:
    # Independent uniform a,b + hard parity factor. Support = 2 entries,
    # not 2^n over a longer chain.
    half = Fraction(1, 2)
    return SparseFactor(
        ["a", "b"],
        [
            {"scope": ["a"], "table": {(0,): half, (1,): half}},
            {"scope": ["b"], "table": {(0,): half, (1,): half}},
            {"scope": ["a", "b"], "table": {(0, 1): Fraction(1, 1), (1, 0): Fraction(1, 1)}},
        ],
    )
