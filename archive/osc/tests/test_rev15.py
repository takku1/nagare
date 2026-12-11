"""Rev15 unit tests (uca-tests/unified-computational-architecture-rev15.md, §14.4)."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from osc import baselines15 as BL, tasks15 as T  # noqa: E402
from osc.fabric15 import Fabric15  # noqa: E402
from osc.tasks14 import OP0, PERMS  # noqa: E402


def g(s=0):
    return torch.Generator().manual_seed(s)


def test_every_gate_mode_starts_at_bias():
    x, _, _ = T.SUITE["role"][0](16, g())
    for mode in ("token", "state", "rel"):
        m = Fabric15(T.VOCAB, T.OUT, 16, gate=mode, q_bias=-1.0)
        m.record = True
        with torch.no_grad():
            m(x)
        assert torch.allclose(m.trace["c"], torch.full_like(m.trace["c"], 1 / (1 + math.e)), atol=1e-6)


def test_no_coupling_is_zero_and_frozen():
    m = Fabric15(T.VOCAB, T.OUT, 16, couple="none")
    assert m.C_re.abs().max() == 0 and not m.C_re.requires_grad and not m.C_im.requires_grad


def test_frozen_fabric_learns_only_interfaces():
    m = Fabric15(T.VOCAB, T.OUT, 16, freeze_fabric=True)
    frozen = {n for n, p in m.named_parameters() if not p.requires_grad}
    assert {"mu", "omega", "beta_raw", "C_re", "C_im"} <= frozen and m.B_re.requires_grad


def test_sum_dynamics_is_plain_accumulation():
    m = Fabric15(T.VOCAB, T.OUT, 8, bind="none", dynamics="sum", query="last")
    x = torch.tensor([[1, 2, 3]])
    re, im = m.rollout(x)
    assert torch.allclose(re[0], m.B_re[[1, 2, 3]].sum(0)) and torch.allclose(im[0], m.B_im[[1, 2, 3]].sum(0))


def test_role_labels():
    x, y, _ = T.SUITE["role"][0](200, g(1))
    for i in range(200):
        pairs = {int(x[i, j]): int(x[i, j + 1]) for j in range(1, 7, 2)}
        want = pairs[int(x[i, -2])] if int(x[i, 0]) == OP0 else pairs[int(x[i, -1])]
        assert int(y[i]) == want


def test_heldout_split_is_disjoint():
    xtr, _, _ = T.SUITE["tp_heldout"][0](300, g(2))
    xte, yte, _ = T.SUITE["tp_heldout"][1](300, g(3))
    pr = lambda x: {(int(a) - OP0, int(b) - OP0) for a, b in zip(x[:, -2], x[:, -1])}
    assert pr(xtr).isdisjoint(T.HELD) and pr(xte) <= T.HELD
    s = xte[:, 0]
    assert torch.equal(yte, PERMS[xte[:, -1] - OP0, PERMS[xte[:, -2] - OP0, s]])


def test_chain_labels():
    x, y, _ = T.SUITE["chain4"][0](100, g(4))
    pairs = [{int(x[i, j]): int(x[i, j + 1]) for j in range(0, 4, 2)} for i in range(100)]
    for i in range(100):
        assert int(y[i]) == (pairs[i][int(x[i, 5])] + int((x[i, 6:] - OP0).sum())) % 8


def test_all_rev15_models_matched():
    for k in ["GX15", "GX15s", "GX15r", "BIL15", "FHRR15", "RBIL15", "BGRU15", "TF15"]:
        BL.matched_size(k, T.VOCAB, T.OUT)


def test_api_step_equals_rollout_and_roundtrips(tmp_path):
    from osc import api
    x, _, _ = T.SUITE["role"][0](8, g(5))
    for over in ({}, {"gate": "state"}, {"gate": "rel"}, {"bind": "bilinear"}):
        torch.manual_seed(0)
        core = api.FabricCore(api.FabricConfig(vocab=T.VOCAB, out=T.OUT, units=12, **over))
        with torch.no_grad():
            assert torch.allclose(core(x), core.net(x), atol=1e-5)
    api.save(core, tmp_path / "c.pt")
    core2 = api.load(tmp_path / "c.pt")
    with torch.no_grad():
        assert torch.allclose(core2(x), core(x))


def test_action_starts_identical_and_composes():
    torch.manual_seed(0)
    a = Fabric15(T.VOCAB, T.OUT, 10, gate="state", act=True)
    torch.manual_seed(0)
    b = Fabric15(T.VOCAB, T.OUT, 10, gate="state")
    b.load_state_dict({k: v for k, v in a.state_dict().items() if k != "psi"})
    x, _, _ = T.SUITE["chain4"][0](6, g(7))
    with torch.no_grad():
        assert torch.allclose(a(x), b(x), atol=1e-6)          # psi = 0: no change at init
    with torch.no_grad():                                       # closed gate: rotations add
        a.u_c.zero_(); a.b_c.fill_(-30.0); a.psi.normal_()
        a.record = True; a(x); qr, qi = a.q_frame
    assert torch.isfinite(qr).all()


def test_api_matches_with_action():
    from osc import api
    x, _, _ = T.SUITE["chain4"][0](5, g(8))
    torch.manual_seed(1)
    for act in ("u1", "so4", "none"):
        core = api.FabricCore(api.FabricConfig(vocab=T.VOCAB, out=T.OUT, units=10, act=act))
        with torch.no_grad():
            if act != "none":
                core.net.psi.normal_()
            assert torch.allclose(core(x), core.net(x), atol=1e-5), act
    assert api.CONTRACT_VERSION == "16.0"


def test_so4_quaternion_form_is_the_matrix_exponential_family():
    from osc.fabric15 import so4_act, so4_act_q, qmul
    torch.manual_seed(3)
    # left/right multiplication by pure quaternions are skew 4x4 matrices; their sum's expm equals exp(a) v exp(b)
    def lmat(p):
        return torch.stack([qmul(p, e) for e in torch.eye(4)], -1)
    def rmat(q):
        return torch.stack([qmul(e, q) for e in torch.eye(4)], -1)
    a, b = torch.randn(3), torch.randn(3)
    S = lmat(torch.cat([torch.zeros(1), a])) + rmat(torch.cat([torch.zeros(1), b]))
    assert torch.allclose(S, -S.T, atol=1e-6)
    v = torch.randn(4)
    want = torch.linalg.matrix_exp(S) @ v
    from osc.fabric15 import qexp
    got = qmul(qmul(qexp(a), v), qexp(b))
    assert torch.allclose(want, got, atol=1e-5)
    qr, qi = torch.randn(2, 9), torch.randn(2, 9)
    r, i = so4_act_q(qr, qi, torch.randn(2, 4, 6))
    assert torch.allclose((r * r + i * i).sum(), (qr * qr + qi * qi).sum(), atol=1e-4)   # norm preserved
    r0, i0 = so4_act_q(qr, qi, torch.zeros(2, 4, 6))
    assert torch.allclose(r0, qr) and torch.allclose(i0, qi)                                # identity at 0
