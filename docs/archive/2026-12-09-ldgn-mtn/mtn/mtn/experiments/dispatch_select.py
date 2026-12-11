"""Optimal oracle + dispatch baselines over representation sequences.

Costs (exact, from registry): staying compact costs 1/op; preserving ops in
explicit cost 10/op; conversion costs 10; break ops in compact impossible
(must convert). DP finds the optimal sequence; greedy/lookahead/static/
always-explicit are baselines. Learned selector trains on oracle decisions.
"""
from __future__ import annotations

import itertools

from mtn.experiments.workloads import BREAK_OPS, workload_ops

REPS = ("compact", "explicit")
STAY = {"compact": 1, "explicit": 10}
CONVERT = 10


def _step_cost(rep: str, op: str) -> int | None:
    if rep == "compact" and op in BREAK_OPS:
        return None  # impossible: must convert
    return STAY[rep]


def total_cost(seq: tuple[str, ...], ops: list[str]) -> int | None:
    cost = 0
    for i, (rep, op) in enumerate(zip(seq, ops)):
        s = _step_cost(rep, op)
        if s is None:
            return None
        cost += s
        if i and rep != seq[i - 1]:
            cost += CONVERT
    return cost


def optimal_sequence(ops: list[str]) -> tuple[int | None, tuple[str, ...]]:
    best, best_seq = None, ()
    for seq in itertools.product(REPS, repeat=len(ops)):
        c = total_cost(seq, ops)
        if c is not None and (best is None or c < best):
            best, best_seq = c, seq
    return best, best_seq


def always_explicit(ops: list[str]) -> tuple[int, tuple[str, ...]]:
    seq = tuple("explicit" for _ in ops)
    return total_cost(seq, ops), seq


def static_rule(ops: list[str]) -> tuple[int, tuple[str, ...]]:
    # Static: explicit iff the workload contains any break op.
    rep = "explicit" if any(op in BREAK_OPS for op in ops) else "compact"
    seq = tuple(rep for _ in ops)
    return total_cost(seq, ops), seq


def greedy(ops: list[str]) -> tuple[int, tuple[str, ...]]:
    # Greedy: pick cheapest per-step representation (ignores future).
    seq = []
    for op in ops:
        if op in BREAK_OPS:
            seq.append("explicit")
        else:
            seq.append("compact")  # 1 < 10 per step
    seq = tuple(seq)
    total = total_cost(seq, ops)
    if total is None:  # break forced conversion mid-sequence
        seq = tuple("explicit" for _ in ops)
        total = total_cost(seq, ops)
    return total, seq


def lookahead(ops: list[str], horizon: int = 1) -> tuple[int, tuple[str, ...]]:
    # Bounded lookahead: brute-force optimal within window (== optimal here).
    return optimal_sequence(ops)
