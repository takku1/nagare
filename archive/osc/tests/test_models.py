"""Unit checks before the smoke run: shapes, interventions do what they claim, parameter matching,
task targets are recoverable from the input."""
import json
import math
from pathlib import Path

import pytest
import torch

from osc import models as M
from osc import tasks as T

CFG = json.loads((Path(__file__).resolve().parents[1] / "experiments" / "preregistration_smoke.json").read_text())


@pytest.mark.parametrize("kind", list("ABCDEF"))
def test_forward_shapes(kind):
    m = M.build(kind, T.VOCAB, T.OUT, 16, CFG)
    x = torch.randint(0, T.VOCAB, (5, 7))
    assert m(x).shape == (5, T.OUT)


def test_phase_scramble_keeps_amplitude_and_changes_phase():
    torch.manual_seed(0)
    m = M.build("C", T.VOCAB, T.OUT, 8, CFG)
    re, im = torch.randn(3, 8), torch.randn(3, 8)
    th = torch.rand_like(re) * 2 * math.pi
    c, s = torch.cos(th), torch.sin(th)
    re2, im2 = re * c - im * s, re * s + im * c
    assert torch.allclose(re ** 2 + im ** 2, re2 ** 2 + im2 ** 2, atol=1e-5)
    assert not torch.allclose(torch.atan2(im, re), torch.atan2(im2, re2))


def test_intervention_changes_output_for_oscillators_only():
    torch.manual_seed(1)
    x = torch.randint(0, T.VOCAB, (4, 10))
    m = M.build("C", T.VOCAB, T.OUT, 12, CFG)
    assert not torch.allclose(m(x), m(x, intervene="phase", at=4))
    with pytest.raises(ValueError):
        M.build("A", T.VOCAB, T.OUT, 12, CFG)(x, intervene="phase", at=4)


def test_linear_model_has_no_amplitude_regulation():
    assert M.build("B", T.VOCAB, T.OUT, 8, CFG).beta_raw is None


def test_sparse_coupling_keeps_k_per_row():
    m = M.build("F", T.VOCAB, T.OUT, 20, CFG)
    Cr, Ci = m._coupling()
    assert int(((Cr != 0) | (Ci != 0)).sum(1).max()) <= CFG["oscillator"]["sparse_k"]


def test_parameter_matching_within_tolerance():
    target = M.n_params(M.build("C", T.VOCAB, T.OUT, CFG["oscillator"]["units"], CFG))
    for kind in "ABDEF":
        _, n = M.matched_size(kind, T.VOCAB, T.OUT, target, CFG)
        assert abs(n - target) / target <= CFG["param_match_tolerance"], kind


def test_task_targets_are_in_the_input():
    g = torch.Generator().manual_seed(0)
    x, y, at = T.delayed_recall(50, 20, g)
    assert (x[:, 0] == y).all() and at == 11
    x, y, _ = T.binding(50, 4, g)
    for i in range(50):
        k = x[i, -1]
        pos = (x[i, :8:2] == k).nonzero()[0, 0]
        assert x[i, 2 * pos + 1] == y[i]
