"""Benchmark tiers: smoke / screening / confirmation (review §2).

Tiers change budgets, never model dimensions, task definitions, or metrics —
a screening result and a confirmation result are the same experiment at
different precision. WORKLOADS are relative to the 5-seed 2000-update baseline
(training share, eval share); actual runtime depends on per-model costs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class Tier:
    name: str
    seeds: Tuple[int, ...]
    updates: int
    eval_n: int
    n_lengths: int  # take the last N eval lengths (primary + longest)
    purpose: str


TIERS = {
    "smoke": Tier("smoke", (1,), 100, 64, 1, "Detect bugs, not effects"),
    "screening": Tier("screening", (1, 2, 3, 4, 5), 750, 256, 2,
                      "Compare architectures; validate budgets vs confirmation"),
    "confirmation": Tier("confirmation", tuple(range(101, 121)), 2000, 1024, 4,
                         "Establish scientific claims"),
}

# Loss-curve keyframes every finished job saves (losses list) so any tier can
# be checked against longer training: 250/500/750/1000/2000.
BUDGET_KEYFRAMES = (250, 500, 750, 1000, 2000)


def tier_lengths(all_lengths: List[int], n: int) -> List[int]:
    """Last n lengths (keeps primary L=256 plus longest extrapolation)."""
    return all_lengths[-n:] if len(all_lengths) >= n else list(all_lengths)
