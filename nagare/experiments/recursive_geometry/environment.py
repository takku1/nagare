"""Three-phase identifiable affine task changes; labels reveal no sharing structure."""
from __future__ import annotations

import numpy as np
import torch


def episode(seed, batch=8, rounds=4, regime="changing"):
    rng = np.random.default_rng(seed)
    fresh_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(77,)))
    common = rng.normal(size=(batch, 2, 2, 2)) * .6
    residual = rng.normal(size=(batch, 5, 2, 2)) * .1
    offsets = rng.normal(size=(batch, 5, 2)) * .3
    m = np.empty((batch, 3, 5, 2, 2))
    for b in range(batch):
        p1 = common[b, [0, 0, 1, 1]] + residual[b, :4]
        p2 = common[b, [0, 1, 0, 1]] + residual[b, :4]
        fifth = rng.normal(size=(2, 2)) * .5
        m[b, 0] = np.concatenate((p1, fifth[None]))
        m[b, 1] = np.concatenate((p2, fifth[None]))
        m[b, 2] = m[b, 0]
        if regime == "stationary":
            m[b, 1] = m[b, 0]
        elif regime == "fresh":
            m[b, 2, :4] = fresh_rng.normal(size=(4, 2, 2)) * .6 + residual[b, :4]
        elif regime != "changing":
            raise ValueError(regime)
        # Counterbalance stable cue labels; E's index is recorded for preservation scoring.
        perm = rng.permutation(5)
        m[b] = m[b][:, perm]
        offsets[b] = offsets[b, perm]
        if b == 0:
            stable = []
        stable.append(int(np.flatnonzero(perm == 4)[0]))
    x = rng.uniform(-1, 1, (batch, 3, rounds, 5, 2))
    y = np.einsum("bpokj,bproj->bprok", m, x) + offsets[:, None, None]
    probe_x = rng.uniform(-1, 1, (batch, 5, 2))
    probe_y = np.einsum("bpokj,boj->bpok", m, probe_x) + offsets[:, None]
    order = np.stack([rng.permutation(5) for _ in range(3 * rounds)]).reshape(3, rounds, 5)
    return dict(m=torch.tensor(m, dtype=torch.float32), offsets=torch.tensor(offsets, dtype=torch.float32),
                x=torch.tensor(x, dtype=torch.float32), y=torch.tensor(y, dtype=torch.float32),
                probe_x=torch.tensor(probe_x, dtype=torch.float32), probe_y=torch.tensor(probe_y, dtype=torch.float32),
                stable=stable, order=order.tolist(), regime=regime)


def raw_query(x):
    # x is B,5,2; one-hot is a stable cue, not a supplied computational subspace.
    b = x.shape[0]
    return torch.cat((x, torch.eye(5)[None].expand(b, -1, -1), torch.zeros(b, 5, 1)), dim=-1)


def raw_one_query(x, op):
    cues = torch.zeros(x.shape[0], 5)
    cues[:, op] = 1
    return torch.cat((x, cues, torch.zeros(x.shape[0], 1)), -1)


def raw_value(value):
    return torch.cat((value, torch.zeros(value.shape[0], 5), torch.ones(value.shape[0], 1)), -1)
