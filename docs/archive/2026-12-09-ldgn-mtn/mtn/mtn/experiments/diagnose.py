"""Phase A diagnosis: per-workload export, paired stats, aliasing."""
from __future__ import annotations

import statistics

from mtn.experiments.dispatch_select import BREAK_OPS
from mtn.experiments.workload_gen import generate
from mtn.lenses.value import choose_by_value, features, predict_value, train_value, value_to_go


def per_workload_rows(seeds, length=8, break_freq=0.25, train_seeds=range(5)):
    w = train_value([generate(s, length, break_freq) for s in train_seeds])
    rows = []
    for s in seeds:
        ops = generate(s, length, break_freq)
        oracle = value_to_go(ops)
        from mtn.experiments.dispatch_select import greedy, total_cost
        gseq = greedy(ops)[1]
        gcost = float(total_cost(gseq, ops))
        seq = choose_by_value(w, ops, depth=2)
        lcost = float(total_cost(seq, ops))
        rows.append({
            "seed": s, "ops": ops,
            "oracle": oracle, "greedy": gcost, "learned": lcost,
            "regret_greedy": (gcost - oracle) / oracle,
            "regret_learned": (lcost - oracle) / oracle,
            "disagree": seq != gseq,
            "pred_error": abs(predict_value(w, features(ops, 0)) - oracle),
        })
    return w, rows


def paired_mean_ci(diffs: list[float]):
    if not diffs:
        return 0.0, 0.0
    m = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    half = 1.96 * sd / (len(diffs) ** 0.5)
    return m, half


def quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    idx = min(len(xs) - 1, max(0, int(q * len(xs))))
    return xs[idx]


def feature_aliasing(ops_list: list[list[str]]) -> int:
    """Count feature-vectors mapping to different greedy actions."""
    from collections import defaultdict
    from mtn.experiments.dispatch_select import greedy
    groups: dict[tuple, set] = defaultdict(set)
    for ops in ops_list:
        _, gseq = greedy(ops)
        for i in range(len(ops)):
            key = tuple(features(ops, i))
            groups[key].add(gseq[i])
    return sum(1 for v in groups.values() if len(v) > 1)
