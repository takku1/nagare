"""Checks for the geometry experiment's controls and tasks before the preregistered run."""
import json
from pathlib import Path

import pytest
import torch

from osc import controls as Ct
from osc import models as M
from osc import tasks_geo as TG

CFG = json.loads((Path(__file__).resolve().parents[1] / "experiments" / "preregistration_smoke.json").read_text())
KINDS = ["A", "IRNN", "ORNN", "LRU", "Cf", "R", "Hq", "N", "Fz"]


@pytest.mark.parametrize("kind", KINDS)
def test_shapes_and_param_matching(kind):
    target = M.n_params(M.build("C", TG.VOCAB, TG.OUT, 48, CFG))
    size, n = Ct.matched_size(kind, TG.VOCAB, TG.OUT, target, CFG)
    assert abs(n - target) / target <= 0.15, (kind, n)
    m = Ct.build(kind, TG.VOCAB, TG.OUT, size, CFG)
    assert m(torch.randint(0, TG.VOCAB, (3, 9))).shape == (3, TG.OUT)


def test_irnn_identity_and_ornn_orthogonal():
    i = Ct.build("IRNN", TG.VOCAB, TG.OUT, 10, CFG)
    assert torch.allclose(i.rnn.weight_hh_l0, torch.eye(10))
    o = Ct.build("ORNN", TG.VOCAB, TG.OUT, 10, CFG)
    W = o.rnn.weight_hh_l0
    assert torch.allclose(W @ W.T, torch.eye(10), atol=1e-5)


def test_lru_is_stable_at_init():
    m = Ct.build("LRU", TG.VOCAB, TG.OUT, 20, CFG)
    mod = torch.exp(-torch.exp(m.nu))
    assert float(mod.min()) >= 0.9 - 1e-4 and float(mod.max()) <= 0.999 + 1e-4


def test_normalized_states_have_unit_modulus():
    m = Ct.build("N", TG.VOCAB, TG.OUT, 12, CFG)
    re, im, _, _ = m.rollout(torch.randint(0, TG.VOCAB, (4, 7)))
    assert torch.allclose(re ** 2 + im ** 2, torch.ones_like(re), atol=1e-4)


def test_relational_only_readout_is_global_rotation_invariant():
    torch.manual_seed(0)
    m = Ct.build("Hq", TG.VOCAB, TG.OUT, 12, CFG)
    x = torch.randint(0, TG.VOCAB, (6, 7))
    a = m(x)
    b = m(x, intervene="global", at=6)        # rotate after the last input: readout sees only the rotation
    assert torch.allclose(a, b, atol=1e-4)


def test_frozen_coupling_does_not_train():
    m = Ct.build("Fz", TG.VOCAB, TG.OUT, 12, CFG)
    assert not m.C_re.requires_grad and not m.C_im.requires_grad


def test_transform_targets():
    g = torch.Generator().manual_seed(0)
    x, y, at = TG.transform(40, 20, g)
    assert ((x[:, 0] + (x[:, -1] - 8)) % 8 == y).all() and x.shape[1] == 23 and at == 11
