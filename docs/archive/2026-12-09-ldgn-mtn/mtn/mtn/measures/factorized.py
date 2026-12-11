"""E3: factorized categorical measures (independent coordinates).

Product of per-coordinate marginals. Coordinate-local maps preserve the
factorization; coupled maps break it (varying conditional required -> panic).
Exact variable elimination via explicit joint enumeration is the reference.
"""
from __future__ import annotations

import itertools
from fractions import Fraction
from typing import Hashable


class FactorizedMeasure:
    def __init__(self, marginals: dict[Hashable, dict[Hashable, Fraction]]):
        for coord, dist in marginals.items():
            if sum(dist.values()) != Fraction(1, 1) or any(v < 0 for v in dist.values()):
                raise ValueError(f"bad marginal on {coord!r}")
        self.marginals = marginals

    def joint(self) -> dict[tuple, Fraction]:
        if not self.marginals:
            return {(): Fraction(1, 1)}
        coords = list(self.marginals)
        out = {}
        for combo in itertools.product(*(list(self.marginals[c]) for c in coords)):
            p = Fraction(1, 1)
            for c, v in zip(coords, combo):
                p *= self.marginals[c][v]
            out[combo] = p
        return out

    def local_pushforward(self, coord: Hashable, fn) -> "FactorizedMeasure":
        dist = self.marginals[coord]
        new = {}
        for s, p in dist.items():
            new[fn(s)] = new.get(fn(s), Fraction(0)) + p
        updated = dict(self.marginals)
        updated[coord] = new
        return FactorizedMeasure(updated)


def require_factorized_after_coupled() -> None:
    raise NotImplementedError(
        "coupled map breaks factorization; fall back to enumeration or report unsupported"
    )
