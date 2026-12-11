"""Tasks for the geometry experiment. Same 18-token vocabulary as tasks.py (kept unchanged for the smoke
test's code hash); operator tokens reuse key tokens 8-11 after the query marker."""
from __future__ import annotations

import torch

from .tasks import BLANK, OUT, QUERY, VOCAB, binding, delayed_recall  # noqa: F401


def transform(n, delay, g):
    """Symbol s, `delay` blanks, query marker, operator o (token 8+o, o in 0..3): answer (s + o) mod 8.
    Needs the stored symbol transformed, not just recalled."""
    s = torch.randint(0, 8, (n,), generator=g)
    o = torch.randint(0, 4, (n,), generator=g)
    x = torch.full((n, delay + 3), BLANK, dtype=torch.long)
    x[:, 0] = s
    x[:, -2] = QUERY
    x[:, -1] = 8 + o
    return x, (s + o) % 8, (delay + 3) // 2


TASKS = {"recall60": lambda n, g: delayed_recall(n, 60, g),
         "recall120": lambda n, g: delayed_recall(n, 120, g),
         "binding2": lambda n, g: binding(n, 2, g),
         "binding4": lambda n, g: binding(n, 4, g),
         "transform20": lambda n, g: transform(n, 20, g)}
