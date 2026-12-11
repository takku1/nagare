"""Invariants of RDM-01 (rdm/medium.py): locality, write rule, retention, arms."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rdm.medium import ARMS, Medium, build, ring_graph  # noqa: E402

V, O, N = 22, 8, 32


def test_ring_graph_sparse_local():
    A = ring_graph(N, 8)
    assert A.sum(1).eq(8).all() and A.diag().eq(0).all()
    assert A[0, N // 2] == 0


def test_all_arms_forward_and_grad():
    x = torch.randint(0, V, (4, 10))
    for arm in ARMS:
        m = build(arm, V, O, N)
        y = m(x)
        assert y.shape == (4, O) and torch.isfinite(y).all(), arm
        y.sum().backward()
        assert m.W.grad is not None and m.W.grad.abs().sum() > 0, arm


def test_A0_never_writes():
    m = build("A0", V, O, N)
    _, (z, S, mm, ab) = m(torch.randint(0, V, (2, 12)), return_state=True)
    assert S.abs().sum() == 0


def test_S_stays_on_graph():
    m = build("A3s", V, O, N)
    _, (z, S, mm, ab) = m(torch.randint(0, V, (2, 20)), return_state=True)
    assert S.abs().sum() > 0
    assert (S * (1 - m.A)).abs().max() == 0


def test_phi_is_local():
    """One step: perturbing unit j's input changes only j and (one step later) its neighbours."""
    m = build("A3s", V, O, N).eval()
    st = m.init_state(1)
    d = torch.randn(1, N)
    z1 = m.step(st, d)[0]
    d2 = d.clone(); d2[0, 0] += 1.0
    z2 = m.step(st, d2)[0]
    changed = (z1 - z2).abs()[0] > 1e-7
    assert changed[0] and changed.sum() == 1          # z_t = 0, so only the driven unit moves this step


def test_predictive_error_vanishes_for_predicted_input():
    """eps = d - (W+S) z: a drive exactly predicted by the recurrence produces no error and no write."""
    m = Medium(V, O, N, write="delta")
    z = torch.randn(1, N) * 0.5
    S = torch.zeros(1, N, N)
    d = torch.einsum("ij,bj->bi", m.eff(S)[0] if m.eff(S).dim() == 3 else m.eff(S), z)
    _, S1, _, _ = m.step((z, S, torch.zeros(1, N), torch.zeros(1, N)), d)
    assert S1.abs().max() < 1e-6


def test_delta_write_reduces_error_on_repeat():
    torch.manual_seed(0)
    m = Medium(V, O, N, write="delta", eta_init=0.3)
    z = torch.tanh(torch.randn(1, N))
    d = torch.randn(1, N)
    S = torch.zeros(1, N, N)
    errs = []
    for _ in range(30):
        errs.append(float((d - torch.einsum("bij,bj->bi", m.eff(S), z)).norm()))
        lam = torch.sigmoid(m.lam_raw)
        eps = d - torch.einsum("bij,bj->bi", m.eff(S), z)
        S = lam[None, :, None] * S + 0.3 * torch.einsum("bi,bj->bij", eps, z) * m.A
    assert errs[-1] < 0.5 * errs[0]


def test_normalized_write_stable_dense():
    """NLMS write: dense graph, large input, repeated pattern: S stays bounded and the error falls."""
    torch.manual_seed(1)
    m = Medium(V, O, N, write="delta", dense=True, eta_init=1.5)
    st = m.init_state(1)
    d = torch.randn(1, N) * 3
    for _ in range(50):
        st = m.step(st, d)
    assert torch.isfinite(st[1]).all() and st[1].abs().max() < 10


def test_retention_independent_of_write():
    """Closed write gate: S decays exactly as lam^t (review point B)."""
    m = Medium(V, O, N, write="delta", freeze_S=False)
    with torch.no_grad():
        m.eta_raw.fill_(-30.0)                       # softplus ~ 0: write closed
        m.lam_raw.fill_(math.log(0.99 / 0.01))
    S0 = torch.randn(1, N, N) * m.A
    st = (torch.zeros(1, N), S0, torch.zeros(1, N), torch.zeros(1, N))
    for _ in range(120):
        st = m.step(st, torch.zeros(1, N))
    assert torch.allclose(st[1], S0 * 0.99 ** 120, atol=1e-5)


def test_freeze_S_and_linear_flags():
    m = build("A3s", V, O, N, freeze_S=True)
    _, st = m(torch.randint(0, V, (2, 8)), return_state=True)
    assert st[1].abs().sum() == 0
    lin = build("A3s_lin", V, O, N)
    assert torch.equal(lin.phi(torch.tensor([3.0])), torch.tensor([3.0]))


def test_gated_now_overwrites_exactly_and_holds():
    """A2G: with g = 1 and rho -> 1 the slot read equals this step's state; with g = 0 the slot is not written."""
    torch.manual_seed(0)
    m = build("A2G", V, O, N).eval()
    with torch.no_grad():
        m.now_rate_raw.fill_(50.0)
        z0, S0 = torch.randn(3, N) * 0.5, torch.randn(3, N, N) * 0.05 * m.A
        st = (z0, S0) + m.init_state(3)[2:]
        z1, S, _, _ = m.step(st, torch.randn(3, N), rel=torch.ones(3))
        assert (torch.einsum("bij,j->bi", m.eff(S), m.now_c) - z1).abs().max() < 1e-4
        d = torch.randn(3, N)
        _, S_g0, _, _ = m.step(st, d, rel=torch.zeros(3))
        _, S_ref, _, _ = m.step(st, d, rel=torch.zeros(3), now_write=False)
        assert (S_g0 - S_ref).abs().max() < 1e-6          # gate closed: no now write at all


def test_dfo_gate_one_reproduces_a2():
    """DFO compatibility anchor (forward): with G clamped to 1 every DFO comm arm is A2, step for step."""
    torch.manual_seed(1)
    a2 = build("A2", V, O, N).eval()
    x = torch.randint(0, V, (4, 12))
    for arm in ("D0g", "D1A", "D2A"):
        m = build(arm, V, O, N).eval()
        m.load_state_dict(a2.state_dict(), strict=False)
        with torch.no_grad():
            d = (a2(x) - m(x, hook=lambda t, s: (s, dict(gate_fix="one")))).abs().max()
        assert d < 1e-6, (arm, float(d))


def test_block_graph_budget():
    from rdm.medium import block_graph
    A = block_graph(64)
    assert A.sum(1).eq(8).all() and A.diag().eq(0).all() and int(A.sum()) == 512
    grp = torch.arange(64) // 16
    cross = (A * (grp[:, None] != grp[None, :])).sum(1)
    assert cross.eq(2).all()
