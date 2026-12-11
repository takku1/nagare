"""Phase B stress workloads: planning-intensive patterns."""
from __future__ import annotations


def long_horizon(n: int = 24) -> list[str]:
    return ["mod"] * (n - 1) + ["coupled_parity"]  # convert late, not early


def alternating(n: int = 24) -> list[str]:
    out = []
    for i in range(n):
        out.append("mod" if i % 2 == 0 else "local_map")
    return out


def delayed_break(n: int = 24, break_at: int = 16) -> list[str]:
    ops = ["mod"] * n
    ops[break_at] = "coupled_parity"
    return ops


def expensive_conversion_workload() -> list[str]:
    # Long compact run then break: early conversion wastes 2x conversions.
    return ["mod", "mod", "mod", "mod", "coupled_parity", "mod", "mod", "mod"]


def opportunity(ops: list[str]) -> float:
    """Max improvement over greedy: regret_greedy = (C_g-C_o)/C_o."""
    from mtn.experiments.dispatch_select import greedy, total_cost
    from mtn.lenses.value import value_to_go
    return (float(total_cost(greedy(ops)[1], ops)) - value_to_go(ops)) / value_to_go(ops)
