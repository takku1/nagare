"""G2: matched A/B/C/C'/D aggregation arms (distribution fidelity).

Arms: A path beam (no merge, identity), B MAX merge, C SUM merge,
C' SUM + fixed potential, D SUM + learned potential (trained elsewhere).
All normalise after aggregation; MAX is a score, not a probability.
"""
from __future__ import annotations

from collections import defaultdict

from mtn.lenses.fixed import tilt
from mtn.measures.finite import FiniteMeasure
from mtn.transport.explicit import transport


def _merge(paths: list[tuple[int, float]], mode: str) -> dict[int, float]:
    out: dict[int, float] = defaultdict(float)
    best: dict[int, float] = {}
    for dest, mass in paths:
        if mode == "max":
            best[dest] = max(best.get(dest, 0.0), mass)
        else:
            out[dest] += mass
    return dict(best) if mode == "max" else dict(out)


def run_arm(name: str, paths: list[tuple[int, float]], scores=None, temperature=1.0) -> FiniteMeasure:
    if name == "A":
        mu = FiniteMeasure({i: m for i, m in enumerate(p[1] for p in paths)})
        return mu.normalised()
    if name == "B":
        return FiniteMeasure(_merge(paths, "max")).normalised()
    if name == "C":
        return FiniteMeasure(_merge(paths, "sum")).normalised()
    if name in ("C′", "C'", "D"):
        merged = FiniteMeasure(_merge(paths, "sum"))
        return tilt(merged, scores or {s: 0.0 for s in merged.weights}, temperature)
    raise ValueError(name)
