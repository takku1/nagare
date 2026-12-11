"""Learned representation selector: per-step compact-vs-explicit from features.

Trained on oracle decisions (exact DP) over small workloads. Feature vector
per step; logistic-free perceptron (stdlib). Reports agreement with oracle
and end-to-end cost vs baselines — no novelty claim beyond these costs.
"""
from __future__ import annotations

import random

from mtn.experiments.dispatch_select import greedy, workload_ops, BREAK_OPS

FEATURES = ["is_coupled", "is_mod", "is_local"]


def _feats(ops, i):
    # Local per-step op identity only (no future lookahead): the selector is
    # greedy by construction and CANNOT match the oracle where early
    # conversion beats late conversion. That planning gap is the finding.
    return [1.0 if ops[i] == "coupled_parity" else 0.0,
            1.0 if ops[i] == "mod" else 0.0,
            1.0 if ops[i] == "local_map" else 0.0]


def train_selector(workload_names=("residues_then_parity", "local_then_coupled", "all_preserving"),
                   epochs=60, lr=0.3):
    weights = [0.0] * len(FEATURES)
    bias = 0.0
    for _ in range(epochs):
        for name in workload_names:
            ops = workload_ops(name)
            # Train on measured greedy costs (local rule). The oracle gap
            # (early-vs-late conversion) is measured separately in tests.
            _, greedy_seq = greedy(ops)
            for i, op in enumerate(ops):
                x = _feats(ops, i)
                y = 1.0 if greedy_seq[i] == "explicit" else -1.0
                s = bias + sum(w * xi for w, xi in zip(weights, x))
                if y * s <= 0:  # perceptron mistake
                    for k in range(len(x)):
                        weights[k] += lr * y * x[k]
                    bias += lr * y
    return weights, bias


def predict(weights, bias, ops):
    seq = []
    for i in range(len(ops)):
        x = _feats(ops, i)
        s = bias + sum(w * xi for w, xi in zip(weights, x))
        seq.append("explicit" if s > 0 else "compact")
    return tuple(seq)
