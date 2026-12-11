"""Phase A integrity: task generators, swap-twin scoring, readout access."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rdm.medium import build  # noqa: E402
from rdm.tasks import SUITE, compose_distract  # noqa: E402
from rdm.tasks_base import BLANK, QUERY, binding_graded  # noqa: E402


def test_swap_twins_differ_only_in_two_values():
    g = torch.Generator().manual_seed(0)
    x, y, x2, y2, P = binding_graded(500, 4, g, twins=True)
    diff = (x != x2)
    assert diff.sum(1).eq(2).all()                      # exactly two positions change
    assert diff[:, 0:8:2].sum() == 0                    # keys never change
    assert (y != y2).all()                              # queried answer changes
    vals, vals2 = x[:, 1:8:2], x2[:, 1:8:2]
    assert torch.equal(vals.sort(1).values, vals2.sort(1).values)   # a swap, not new values


def test_key_blind_model_scores_zero_pair_correct():
    g = torch.Generator().manual_seed(1)
    x, y, x2, y2, _ = binding_graded(500, 4, g, twins=True)
    # a model that ignores the queried key and answers the first value
    a, a2 = x[:, 1], x2[:, 1]
    pc = (a.eq(y) & a2.eq(y2)).float().mean()
    assert pc < 0.3                                     # cannot be right on both twins except by the swap structure


def test_fresh_pairs_per_episode():
    g = torch.Generator().manual_seed(2)
    x, _, _ = binding_graded(2000, 4, g)
    pairs = {tuple(r.tolist()) for r in x[:, :8]}
    assert len(pairs) > 1990                            # almost no repeated episodes: no fixed mapping to memorize
    k0v = torch.stack([x[:, 0], x[:, 1]], 1)
    # the value bound to a given key varies across episodes
    vals_for_key8 = x[x[:, 0] == 8][:, 1].unique()
    assert len(vals_for_key8) == 8


def test_train_and_eval_streams_disjoint_seeds():
    tr, te = SUITE["bg4"]
    a = tr(64, torch.Generator().manual_seed(100))[0]
    b = te(64, torch.Generator().manual_seed(10_100))[0]
    assert not torch.equal(a, b)


def test_distract_layout():
    x, y, _ = compose_distract(100, 2, 16, torch.Generator().manual_seed(3))
    assert x.shape[1] == 23 and (x[:, 4] == QUERY).all()
    d = x[:, 6:22]
    assert ((d == BLANK) | (d < 8)).all()


def test_readout_sees_only_final_activity():
    """The decoder is linear on z after the last step: S at the end has no direct path to the output."""
    m = build("A3s", 22, 8, 32).eval()
    x = torch.randint(0, 22, (4, 10))
    with torch.no_grad():
        y, (z, S, mm, ab) = m(x, return_state=True)
        assert torch.allclose(y, m.out(z), atol=1e-6)
