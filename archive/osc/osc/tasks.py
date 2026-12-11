"""Smoke tasks (rev12 Section 7). Shared vocabulary of 18 tokens: 0-7 symbols/values, 8-15 keys,
16 blank, 17 query marker. Targets are in 0-7, so chance is 1/8."""
from __future__ import annotations

import torch

VOCAB, OUT = 18, 8
BLANK, QUERY = 16, 17


def delayed_recall(n, delay, g):
    s = torch.randint(0, 8, (n,), generator=g)
    x = torch.full((n, delay + 2), BLANK, dtype=torch.long)
    x[:, 0] = s
    x[:, -1] = QUERY
    return x, s, (delay + 2) // 2          # intervention after the middle position


def binding(n, pairs, g):
    keys = torch.stack([torch.randperm(8, generator=g)[:pairs] for _ in range(n)]) + 8
    vals = torch.randint(0, 8, (n, pairs), generator=g)
    x = torch.empty((n, 2 * pairs + 2), dtype=torch.long)
    x[:, 0:2 * pairs:2] = keys
    x[:, 1:2 * pairs:2] = vals
    x[:, -2] = QUERY
    q = torch.randint(0, pairs, (n,), generator=g)
    x[:, -1] = keys[torch.arange(n), q]
    return x, vals[torch.arange(n), q], pairs          # intervene after the pairs are half shown


def make(task, n, cfg, g):
    t = cfg["tasks"][task]
    if task == "delayed_recall":
        return delayed_recall(n, t["delay"], g)
    return binding(n, t["pairs"], g)
