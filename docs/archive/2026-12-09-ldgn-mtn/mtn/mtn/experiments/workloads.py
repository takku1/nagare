"""Multi-step workloads: closure-preserving + closure-breaking sequences.

Workload = list of operator names. Break operators require conversion to
finite (fallback + cost) in every strategy.
"""
from __future__ import annotations

BREAK_OPS = {"coupled_parity", "nonlinear_tilt"}

WORKLOADS: dict[str, list[str]] = {
    "residues_then_parity": ["mod", "mod", "coupled_parity"],
    "local_then_coupled": ["local_map", "coupled_parity", "mod"],
    "all_preserving": ["mod", "mod", "local_map"],
}


def workload_ops(name: str) -> list[str]:
    return WORKLOADS[name]
