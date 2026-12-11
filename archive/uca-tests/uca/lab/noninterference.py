"""Four-channel non-interference harness (rev10 Section 4).

A `search(task, state)` returns an Observation. `state` holds public data and a protected
oracle. Two states that agree on public data and differ only in the oracle must produce:
  1. the same verifier outputs and action trace,
  2. the same cache contents,
  3. the same candidate metadata,
  4. timing distributions that cannot be told apart (rank-sum test, alpha).
The harness is only trusted if it flags known-leaky searches (positive controls, tests/).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from scipy.stats import mannwhitneyu


@dataclass
class Observation:
    verdicts: tuple
    trace: tuple
    cache: frozenset
    metadata: tuple
    seconds: float = 0.0


@dataclass
class Report:
    channels: dict = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        return all(self.channels.values())


def check(search, tasks, state_a, state_b, reps=15, alpha=0.01) -> Report:
    ch = {"trace_and_verdicts": True, "cache": True, "metadata": True, "timing": True}
    ta, tb = [], []
    for task in tasks:
        oa, ob = search(task, state_a), search(task, state_b)
        ch["trace_and_verdicts"] &= oa.trace == ob.trace and oa.verdicts == ob.verdicts
        ch["cache"] &= oa.cache == ob.cache
        ch["metadata"] &= oa.metadata == ob.metadata
    for _ in range(reps):        # interleaved to cancel drift
        for task in tasks:
            ta.append(search(task, state_a).seconds); tb.append(search(task, state_b).seconds)
    if len(set(ta + tb)) > 1:
        ch["timing"] = mannwhitneyu(ta, tb).pvalue >= alpha
    return Report(ch)
