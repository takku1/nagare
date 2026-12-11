"""Representation-independent measure interface.

Every representation exposes mass(), support_or_descriptor(), query(event),
transport(kernel), tilt(potential), readout(map), approximate(budget).
Conversions are exact where stated; approximate() never claims exact.
"""
from __future__ import annotations

from typing import Protocol


class Measure(Protocol):
    def mass(self) -> float: ...
    def support_or_descriptor(self) -> str: ...
    def query(self, event) -> float: ...
    def readout(self, fn) -> "Measure": ...


# Registry: (from_repr, to_repr) -> entry with costs/exactness.
CONVERSION_REGISTRY: dict[tuple[str, str], dict] = {
    ("residue", "finite"): {"exact": True, "convert_cost": lambda n, m: n,
                             "execute_cost": lambda m: m, "memory": lambda m: m},
    ("finite", "residue"): {"exact": True, "convert_cost": lambda n, m: n,
                            "execute_cost": lambda: 1, "memory": lambda: 4},
    ("factorized", "finite"): {"exact": True, "convert_cost": lambda d: d,
                               "execute_cost": lambda n: n, "memory": lambda n: n},
    ("finite", "factorized"): {"exact": True, "convert_cost": lambda n: n,
                               "execute_cost": lambda d: d, "memory": lambda d: d},
}


def conversion_entry(src: str, dst: str) -> dict:
    try:
        return CONVERSION_REGISTRY[(src, dst)]
    except KeyError:
        raise NotImplementedError(f"no conversion {src!r} -> {dst!r}")
