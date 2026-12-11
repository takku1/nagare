"""Closure registry (G0: E1 entries + negative entries)."""
from __future__ import annotations

from fractions import Fraction

from mtn.measures.residue import UniformInterval
from mtn.transport.compact import compact_residue, query_residue


def supported(input_family: str, operator: str, preconditions: dict) -> dict:
    """Returns transform descriptor or raises for unsupported combinations."""
    if (input_family, operator) == ("uniform_interval", "mod"):
        iv = UniformInterval(preconditions["N"], preconditions["m"])
        return {"output_family": "residue_histogram", "exact": True,
                "query": lambda j: query_residue(iv, j),
                "materialise": lambda: compact_residue(iv)}
    raise NotImplementedError(f"unsupported: {input_family!r} + {operator!r}")
