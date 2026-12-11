"""Cost-to-go learning (1.5): imitation (F) vs value prediction (G).

Trained on OPTIMAL oracle decisions/value targets (not greedy). Value
predictor: linear model over (is_coupled, remaining_ops, has_future_break)
fit to oracle value-to-go by least squares (stdlib normal equations).
"""
from __future__ import annotations

import itertools

from mtn.experiments.dispatch_select import optimal_sequence, total_cost, BREAK_OPS, REPS

# ---- synthetic-cost oracle with explicit value function ----

STAY = {"compact": 1, "explicit": 10}
CONVERT = 10


def value_to_go(ops: list[str], i: int = 0) -> float:
    """Optimal remaining cost from step i, assuming start in best rep offset 0."""
    _, seq = optimal_sequence(ops[i:])
    return float(total_cost(seq, ops[i:]))


def features(ops: list[str], i: int):
    return [
        1.0 if ops[i] in BREAK_OPS else 0.0,
        float(len(ops) - i),
        1.0 if any(o in BREAK_OPS for o in ops[i + 1:]) else 0.0,
        1.0 if ops[i] == "mod" else 0.0,
        1.0 if ops[i] == "local_map" else 0.0,
    ]


def fit_linear(rows: list[tuple[list[float], float]]):
    # Least squares via normal equations + Gaussian elimination (tiny dim).
    d = len(rows[0][0]) + 1  # +1 bias
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for x, y in rows:
        xh = x + [1.0]
        for i in range(d):
            b[i] += xh[i] * y
            for j in range(d):
                A[i][j] += xh[i] * xh[j]
    # add ridge for stability
    for i in range(d):
        A[i][i] += 1e-6
    # solve Ax=b
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(d):
        piv = max(range(col, d), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        div = M[col][col]
        M[col] = [v / div for v in M[col]]
        for r in range(d):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [v - f * w for v, w in zip(M[r], M[col])]
    return [M[i][d] for i in range(d)]


def predict_value(weights: list[float], x: list[float]) -> float:
    return sum(w * xi for w, xi in zip(weights, x + [1.0]))


def train_value(workloads: list[list[str]]):
    rows = []
    for ops in workloads:
        for i in range(len(ops)):
            rows.append((features(ops, i), value_to_go(ops, i)))
    return fit_linear(rows)


def choose_by_value(weights, ops: list[str], depth: int = 2):
    """Value-guided bounded search: argmin over seq of immediate cost +
    predicted value-to-go at horizon depth (exhaustive within window)."""
    best, best_seq = None, None
    horizon = min(depth, len(ops))
    for seq in itertools.product(REPS, repeat=horizon):
        c = total_cost(seq, ops[:horizon])
        if c is None:
            continue
        # immediate + predicted future (linear model at horizon position)
        tail = predict_value(weights, features(ops, min(horizon, len(ops) - 1))) if horizon < len(ops) else 0.0
        score = c + max(tail, 0.0)
        if best is None or score < best:
            best, best_seq = score, seq
    # extend to full length greedily-after-horizon: repeat last choice rule
    full = list(best_seq)
    for i in range(horizon, len(ops)):
        full.append("explicit" if ops[i] in BREAK_OPS else "compact")
    return tuple(full)
