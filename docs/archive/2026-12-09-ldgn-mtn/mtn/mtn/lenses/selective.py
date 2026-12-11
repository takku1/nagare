"""Phase C selective deliberation: learn when greedy is wrong.

Δ(z,a) = V_g(z) - Q_g(z,a). Learn Δ from oracle-vs-greedy gaps per state.
Also: oracle-action imitation + binned nonlinear value (piecewise means).
"""
from __future__ import annotations

from collections import defaultdict

from mtn.experiments.dispatch_select import BREAK_OPS, greedy, total_cost
from mtn.lenses.value import features


def greedy_remaining(ops: list[str], i: int) -> float:
    _, gseq = greedy(ops)
    return float(total_cost(gseq[i:], ops[i:]) or 0)


def learn_delta(workloads: list[list[str]]):
    """Mean Δ per feature-bucket, Δ = V_g − Q_g with greedy continuation (exact)."""
    deltas = {}
    for ops in workloads:
        _, gseq = greedy(ops)
        for i in range(len(ops)):
            keep = gseq[i]
            alt = "explicit" if keep == "compact" else "compact"
            if alt == "compact" and ops[i] in BREAK_OPS:
                continue
            alt_seq = tuple(gseq[:i] + (alt,) + gseq[i + 1:])
            qa = total_cost(alt_seq, ops)
            if qa is None:
                continue
            deltas[tuple(features(ops, i))] = float(total_cost(gseq, ops) - qa)
    agg: dict[tuple, list[float]] = defaultdict(list)
    for k, d in deltas.items():
        agg[k].append(d)
    return {k: sum(v) / len(v) for k, v in agg.items()}


def nonlinear_value_fit(workloads: list[list[str]]):
    """Binned means over (is_coupled, remaining) — nonparametric baseline."""
    from mtn.lenses.value import value_to_go
    table: dict[tuple, list[float]] = defaultdict(list)
    for ops in workloads:
        for i in range(len(ops)):
            key = (ops[i] in BREAK_OPS, len(ops) - i)
            table[key].append(value_to_go(ops, i))
    return {k: sum(v) / len(v) for k, v in table.items()}


def predict_nonlinear(table: dict, ops: list[str], i: int) -> float:
    key = (ops[i] in BREAK_OPS, len(ops) - i)
    return table.get(key, 0.0)


def selective_choose(delta_table: dict, ops: list[str]):
    """Follow greedy unless predicted Δ > 0 for deviating (learned trigger)."""
    _, gseq = greedy(ops)
    out = list(gseq)
    for i in range(len(ops)):
        d = delta_table.get(tuple(features(ops, i)), 0.0)
        if d > 0 and out[i] == "compact" and ops[i] not in BREAK_OPS:
            out[i] = "explicit"
    return tuple(out)
