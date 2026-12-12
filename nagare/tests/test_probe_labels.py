"""Deterministic fixtures for probe role labels (regression: 2026-12-12 audit).

Pair completion is positional (second token of a pair), never directional.
transfer_probe.py once mirrored the completing/opening codes with the token
order; these fixtures pin the correct behavior under every tested ordering.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "weighted_plasticity"))

from it2_probe import gen_study


def study_roles(role, kv):
    return [int(role[0, t]) for t in range(2 * kv)]


def test_adjacent_kv_order_positional():
    g = torch.Generator().manual_seed(0)
    _, _, role = gen_study(4, 64, 4, g, 1024)
    assert study_roles(role, 4) == [0, 1, 2, 1, 2, 1, 2, 1]


def test_adjacent_vk_order_same_positions():
    # Flipped within-pair order must NOT move the completing code: t=1 still
    # completes a pair. This is the exact regression case.
    g = torch.Generator().manual_seed(0)
    _, _, role = gen_study(4, 64, 4, g, 1024, flip=True)
    got = study_roles(role, 4)
    assert got[1::2] == [1] * 4, got
    assert got[2::2] == [2] * 3, got
    assert got[0] == 0, got


def test_gaps_keep_pair_boundaries():
    g = torch.Generator().manual_seed(1)
    _, _, role = gen_study(4, 128, 4, g, 1024, gaps=True)
    flat = role[0].tolist()
    # Every completing position is immediately preceded by its pair opening.
    for t, code in enumerate(flat):
        if code == 1:
            assert flat[t - 1] in (0, 2), (t, flat[max(0, t - 3):t + 2])
    # Pair count preserved: one completing label per pair per episode.
    assert (role[:, :] == 1).sum().item() == 4 * 4


def test_queries_and_fillers_labeled():
    g = torch.Generator().manual_seed(2)
    x, y, role = gen_study(4, 64, 4, g, 1024)
    queried = (y != -100)
    assert ((role == 3) == queried).all()
    filler = (~queried) & (role == 4)
    assert filler.any()
