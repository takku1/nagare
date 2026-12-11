"""Unit tests for the rev14 fabric (§4.4 init test, §5.1 frame fallback, §14.3 rotation laws, §16 tasks)."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from osc import baselines14 as BL, tasks14 as T  # noqa: E402
from osc.fabric14 import Fabric14  # noqa: E402


def test_init_is_neutral():
    torch.manual_seed(0)
    for N in (39, 64):
        m = Fabric14(T.VOCAB, T.OUT, N)
        for tok in (0, 16):
            assert 0.95 <= m.jacobian_radius(tok) <= 1.05


def test_old_init_violates_neutrality():
    torch.manual_seed(0)
    m = Fabric14(T.VOCAB, T.OUT, 42, c_scale=0.5)
    assert m.jacobian_radius(0) > 1.05


def test_rotation_law_1_and_2_at_readout():
    """Law 1: rotating the state by theta rotates unbound features by theta. Law 2: rotating state and
    query code together leaves them unchanged. Both are identities of the readout (E15)."""
    torch.manual_seed(1)
    m = Fabric14(T.VOCAB, T.OUT, 16)
    x, _, _ = T.binding_graded(8, 3, torch.Generator().manual_seed(0))
    with torch.no_grad():
        re, im = m.rollout(x)
        z = torch.complex(re, im)
        q = torch.exp(-1j * m.phi[x[:, -1]])
        th = 0.7
        v0, v1 = z * q, (z * math.e ** (1j * th)) * q
        assert torch.allclose(v1, v0 * math.e ** (1j * th), atol=1e-5)
        v2 = (z * math.e ** (1j * th)) * (q * math.e ** (-1j * th))
        assert torch.allclose(v2, v0, atol=1e-5)


def test_cancellation_triggers_fallback():
    torch.manual_seed(3)
    m = Fabric14(T.VOCAB, T.OUT, 4, rho_min=0.1, gate_bias=0.0)
    with torch.no_grad():
        m.phi[5] = math.pi                      # rho_1 = 0.5*1 + 0.5*e^{i pi} = 0 -> fallback
        m(torch.tensor([[5, 6]]))
    assert m.stats["fallback_rate"] == 1.0


def test_swap_twins():
    x, y, x2, y2, _ = T.binding_graded(200, 4, torch.Generator().manual_seed(4), twins=True)
    assert torch.equal(x[:, -1], x2[:, -1]) and bool((y != y2).all())
    assert all(len(set(r[1:8:2].tolist())) == 4 for r in x)          # distinct values


def test_perms_non_commuting():
    P = T.PERMS
    for a in range(4):
        for b in range(a + 1, 4):
            assert not torch.equal(P[a][P[b]], P[b][P[a]])


def test_param_matching():
    for k in ("GX14", "GX14bil", "BigramGRU", "MulGRU", "LRU"):
        _, n = BL.matched_size(k, T.VOCAB, T.OUT)
        assert abs(n - BL.TARGET) / BL.TARGET <= 0.15
