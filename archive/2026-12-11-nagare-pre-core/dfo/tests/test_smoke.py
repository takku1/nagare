"""DFO smoke tests: every number and invariant the spec states, checked against code (nagare-dfo v0.5).

Run from nagare/:  py -m pytest dfo/tests -q
Standalone: imports only dfo.* plus numpy / scipy / torch. The native-parity bridge lives in test_parity_native.py.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dfo import graph as G  # noqa: E402
from dfo import stats as ST  # noqa: E402
from dfo import tasks as T  # noqa: E402
from dfo.model import ARMS, DFO, answer_loss, timescale_draws  # noqa: E402

torch.set_num_threads(2)
GRAPH = G.random_graph()


def _t(b):
    return torch.as_tensor(b.u), torch.as_tensor(b.mask), torch.as_tensor(b.y)


# ---------------------------------------------------------------- graph
def test_standalone_graph_contract():
    e = GRAPH.edges
    assert GRAPH.N == 64 and GRAPH.E == 512
    assert (e[:, 0] != e[:, 1]).all()
    for i in range(64):
        s = e[e[:, 0] == i, 1]
        assert len(s) == 8 and len(set(s.tolist())) == 8
    assert G.is_strongly_connected(64, e) and G.scc_count(64, e) == 1
    assert (np.lexsort((e[:, 1], e[:, 0])) == np.arange(512)).all()          # sorted (receiver, sender)


def test_graph_deterministic_and_hashed():
    g2 = G.random_graph()
    assert g2.sha256 == GRAPH.sha256 and g2.rejections == GRAPH.rejections


def test_factorial_graph_contract():
    g = G.factorial_graph()
    e = g.edges
    grp = e // 16
    for i in range(64):
        rows = e[e[:, 0] == i]
        own = rows[grp[e[:, 0] == i, 1] == i // 16, 1]
        oth = rows[grp[e[:, 0] == i, 1] != i // 16, 1]
        assert len(own) == 6 and len(set(own.tolist())) == 6 and i not in own
        assert len(oth) == 2 and len(set(oth.tolist())) == 2
    assert g.E == 512 and G.scc_count(64, e) == 1


def test_scc_counter_detects_split():
    e = np.array([(1, 0), (0, 1), (3, 2), (2, 3)])
    assert G.scc_count(4, e) == 2 and not G.is_strongly_connected(4, e)


def test_rejection_cap_raises():
    with pytest.raises(RuntimeError):
        G.random_graph(N=8, k=1, max_reject=0, seed=1)        # k = 1 on 8 nodes is almost never one SCC


# ---------------------------------------------------------------- tokens and tasks
def test_token_layout():
    assert T.U_DIM == 41 == 5 + 16 + 16 + 4
    u = T.tok("BIND", 3, 5)
    assert u[0] == 1 and u[T.K0 + 3] == 1 and u[T.V0 + 5] == 1 and u.sum() == 3
    assert T.tok("BLANK").sum() == 0
    assert T.tok("ANSWER").sum() == 1 and T.tok("ANSWER")[4] == 1
    q = T.tok("QUERY", key=2)
    assert q[1] == 1 and q[T.V0:].sum() == 0


def test_selection_episode_contract():
    rng = T.stream("train", 100)
    us, ys, meta = T.selection_episode(rng, 4, 8)
    assert len(us) == T.episode_length(4, 8) == 4 + 2 * 8 + 4
    ans = [t for t in range(len(us)) if us[t][4] == 1]
    assert [t for t, y in enumerate(ys) if y >= 0] == ans and len(ans) == 2
    for t in ans:
        assert us[t].sum() == 1                                   # ANSWER carries no key, no value
    k1, k2 = meta["queried"]
    assert k1 != k2 and ys[ans[0]] == meta["vals"][k1] and ys[ans[1]] == meta["vals"][k2]
    assert len(set(meta["keys"])) == 4 and len(set(meta["vals"])) == 4


def test_episode_length_bounds():
    assert T.episode_length(8, 64) == 140
    assert T.episode_length(8, 64, binding="two_token") == 148
    rng = T.stream("eval", 0)
    us, _, _ = T.selection_episode(rng, 3, 4, binding="two_token")
    assert len(us) == T.episode_length(3, 4, binding="two_token")


def test_padding_and_streams_disjoint():
    b = T.selection_batch(T.stream("train", 100), 32)
    L = b.u.shape[1]
    for i in range(32):
        n = int(b.mask[i].sum())
        assert b.u[i, n:].sum() == 0 and (b.y[i, n:] == -1).all()
    a = T.selection_batch(T.stream("train", 100), 8).u
    c = T.selection_batch(T.stream("eval", 100), 8).u
    assert a.shape != c.shape or not np.array_equal(a, c)
    assert L <= T.episode_length(4, 16)


def test_operators_bijective_and_pair_structure():
    for f in T.OPS:
        assert sorted(f(x) for x in range(16)) == list(range(16))
    for a, b in T.HELD_OUT_PAIRS:
        assert any(T.order_sensitive(a, b, x) for x in range(16))
    commuting = [p for p in T.train_pairs() if p[0] != p[1] and not any(T.order_sensitive(*p, x) for x in range(16))]
    assert commuting, "training must include commuting pairs"
    assert len(T.train_pairs()) == 12


def test_operator_algebra_facts():
    """Measured commutation table: f3 (XOR 8 = +8 mod 16) commutes with every operator; every pair of distinct
    operators in {f0, f1, f2} disagrees on all 16 inputs. So every held-out example is order-sensitive, and the only
    noncommuting pairs left in training are (1,2) and (2,1)."""
    assert all((x ^ 8) == (x + 8) % 16 for x in range(16))
    table = [[sum(T.order_sensitive(a, b, x) for x in range(16)) for b in range(4)] for a in range(4)]
    assert table == [[0, 16, 16, 0], [16, 0, 16, 0], [16, 16, 0, 0], [0, 0, 0, 0]]
    nc_train = [p for p in T.train_pairs() if table[p[0]][p[1]] > 0]
    assert nc_train == [(1, 2), (2, 1)]


def test_composition_controls_same_length():
    for fo in (None, "mask", "blank"):
        us, ys, meta = T.composition_episode(T.stream("train", 1), 3, 4, (0, 2, 1), final_only=fo)
        assert len(us) == 3 + 1 + 3 * (4 + 2)
        sup = [y for y in ys if y >= 0]
        assert sup[-1] == meta["chain"][-1]
        assert len(sup) == (3 if fo is None else 1)
        if fo == "blank":
            assert sum(int(u[4]) for u in us) == 1


# ---------------------------------------------------------------- model accounting
@pytest.mark.parametrize("arm,n", [("D-2", 64), ("D-1", 576), ("D0", 576), ("D1", 576), ("D2", 1088),
                                   ("D3", 1088), ("D4", 1152), ("D5", 1152), ("D6", 1152)])
def test_evolving_state_counts(arm, n):
    assert DFO(arm, GRAPH).evolving_scalars() == n


def test_gate_parameter_counts():
    assert DFO("D1", GRAPH).gate_params() == 65
    assert DFO("D1-pad", GRAPH).gate_params() == 73
    assert DFO("D2", GRAPH).gate_params() == 73


def test_w_init_scale():
    torch.manual_seed(0)
    w = torch.cat([DFO("D0", GRAPH).W.detach() for _ in range(20)])
    assert abs(float(w.var()) - 0.03125) < 0.003


# ---------------------------------------------------------------- budget and gates
def test_budget_worked_example():
    tiny = G.Graph(3, np.array([(2, 0), (2, 1)]), 0, 0, "")
    m = DFO("D3", tiny, budget=1.0)
    g = m.budget(torch.tensor([[0.8, 0.6]]), 1.0)
    assert torch.allclose(g, torch.tensor([[4 / 7, 3 / 7]])) and abs(float(g.sum()) - 1) < 1e-6


def test_budget_only_rescales_over_budget_rows():
    m = DFO("D3", GRAPH, budget=4.0)
    g = m.budget(torch.full((1, 512), 0.4), 4.0)                     # row sum 3.2 < 4: untouched
    assert torch.allclose(g, torch.full((1, 512), 0.4))


@pytest.mark.parametrize("B", [2.0, 4.0, 6.0, 8.0])
def test_d0_budget_is_min_one_b_over_8(B):
    m = DFO("D0-budget", GRAPH, budget=B)
    g = m.gain(torch.zeros(1, 512, 7), torch.zeros(1, 512))
    assert torch.allclose(g, torch.full((1, 512), min(1.0, B / 8)))


def test_d0_half_equals_d0_budget_only_at_4():
    for B in (2.0, 4.0, 6.0, 8.0):
        g = DFO("D0-budget", GRAPH, budget=B).gain(torch.zeros(1, 512, 7), torch.zeros(1, 512))
        assert torch.allclose(g, torch.full_like(g, 0.5)) == (B == 4.0)


def test_gain_range_and_r_bound():
    assert abs(torch.sigmoid(torch.tensor(-4.0)).item() - 0.018) < 5e-4
    assert abs(torch.sigmoid(torch.tensor(4.0)).item() - 0.982) < 5e-4
    torch.manual_seed(0)
    m = DFO("D2", GRAPH)
    with torch.no_grad():
        m.gate.l2.weight.mul_(1000)                                 # push f to its +-4 bounds
        b = T.selection_batch(T.stream("train", 0), 4)
        _, st = m(torch.as_tensor(b.u), torch.as_tensor(b.mask), return_states=True)
    r = torch.stack([s[3] for s in st])
    assert r.abs().max() <= 4.0 and r.abs().max() > 3.0      # FP32 tanh saturates: r reaches exactly +-4


def test_initial_gains_near_half():
    torch.manual_seed(0)
    b = T.selection_batch(T.stream("train", 0), 8)
    u = torch.as_tensor(b.u)
    for arm in ("D1", "D2", "D2-static"):
        m = DFO(arm, GRAPH)
        z, S, mm, r = m.init_state(8)
        g = m.gain(m.xi(z, mm, m.W.expand(8, -1), r), r)
        assert (g - 0.5).abs().max() < 0.05, arm
    assert DFO("D0", GRAPH).gain(torch.zeros(1, 512, 7), torch.zeros(1, 512)).eq(1).all()
    assert u.shape[-1] == 41


# ---------------------------------------------------------------- dynamics
def test_all_arms_forward_backward_finite():
    b = T.selection_batch(T.stream("train", 3), 4, Ps=(2,), Ds=(4,))
    u, mk, y = _t(b)
    for arm in ARMS:
        torch.manual_seed(0)
        m = DFO(arm, GRAPH)
        out = m(u, mk)
        assert out.shape == (4, u.shape[1], 16) and torch.isfinite(out).all(), arm
        loss = answer_loss(out, y)
        loss.backward()
        gn = [p.grad for p in m.parameters() if p.requires_grad and p.grad is not None]
        assert gn and all(torch.isfinite(g).all() for g in gn), arm


def test_d_minus_1_has_no_transmission_and_d_minus_2_no_trace():
    b = T.selection_batch(T.stream("train", 4), 2)
    u, mk, _ = _t(b)
    m = DFO("D-1", GRAPH)
    with torch.no_grad():
        _, st = m(u, mk, return_states=True)
        # z depends only on the current input: z_t = tanh(B u_t + b^z) on real steps
        z_ref = torch.tanh(m.Bin(u) + m.bz)
        real = mk.bool()
        assert torch.allclose(torch.stack([s[0] for s in st], 1)[real], z_ref[real], atol=1e-6)
        assert any(s[1].abs().sum() > 0 for s in st)
    m2 = DFO("D-2", GRAPH)
    with torch.no_grad():
        _, st2 = m2(u, mk, return_states=True)
    assert all(s[1].abs().sum() == 0 for s in st2)


def test_padding_freezes_state():
    m = DFO("D6", GRAPH)
    X = tuple(torch.randn_like(x) * 0.1 for x in m.init_state(2))
    u = torch.as_tensor(np.stack([T.tok("BIND", 1, 2), T.tok("BIND", 3, 4)]))
    new, _ = m.step(X, u, mask=torch.tensor([0.0, 1.0]))
    for a, b in zip(new, X):
        assert torch.equal(a[0], b[0])
    assert not torch.equal(new[0][1], X[0][1])


def test_error_is_ungated():
    """eps uses M = W + S, never G: D0 and D-1 write the same first increment from the same state."""
    torch.manual_seed(0)
    m0 = DFO("D0", GRAPH)
    m1 = DFO("D-1", GRAPH)
    m1.load_state_dict(m0.state_dict())
    X = (torch.randn(2, 64) * 0.5, torch.randn(2, 512) * 0.1, torch.zeros(2, 64), torch.zeros(2, 512))
    u = torch.as_tensor(np.stack([T.tok("BIND", 1, 2), T.tok("QUERY", key=5)]))
    with torch.no_grad():
        assert torch.allclose(m0.step(X, u)[0][1], m1.step(X, u)[0][1], atol=1e-7)


def test_write_is_nlms_with_receiver_normalizer():
    m = DFO("D0", GRAPH)
    z = torch.randn(1, 64) * 0.5
    S = torch.zeros(1, 512)
    u = torch.as_tensor(T.tok("BIND", 0, 0))[None]
    with torch.no_grad():
        (_, S1, _, _), _ = m.step((z, S, torch.zeros(1, 64), torch.zeros(1, 512)), u)
        d = torch.tanh(m.Bin(u))
        zj = z[:, m.send]
        eps = d - m._rowsum(m.W * zj)
        norm = 1 + m._rowsum(zj * zj)
        exp = (0.5 * eps / norm)[:, m.recv] * zj
    assert torch.allclose(S1, exp.clamp(-2, 2), atol=1e-6)


def test_trace_clip_and_freeze_variants():
    X0 = (torch.zeros(1, 64), torch.full((1, 512), 1.0), torch.zeros(1, 64), torch.zeros(1, 512))
    u = torch.zeros(1, 41)
    for arm, lam in (("D6-p0", 0.99), ("D6-l1p0", 1.0)):
        m = DFO(arm, GRAPH)
        X = X0
        with torch.no_grad():
            for _ in range(50):
                X, _ = m.step(X, u)
        assert torch.allclose(X[1], torch.full((1, 512), lam ** 50), atol=1e-5), arm
    m = DFO("D0", GRAPH)
    big = (torch.ones(1, 64), torch.full((1, 512), 1.99), torch.zeros(1, 64), torch.zeros(1, 512))
    with torch.no_grad():
        for _ in range(20):
            big, _ = m.step(big, torch.as_tensor(T.tok("BIND", 1, 1))[None] * 5)
    assert big[1].abs().max() <= 2.0


def test_d6_fixed_permission_value():
    assert abs(torch.sigmoid(torch.tensor(4.0)).item() - 0.982) < 5e-4
    m = DFO("D6", GRAPH)
    xi = torch.randn(3, 512, 7)
    assert torch.allclose(torch.sigmoid(xi @ m.pv + m.pc), torch.full((3, 512), float(torch.sigmoid(torch.tensor(4.0)))))


def test_timescale_draws_and_mean_control():
    a, b, g = timescale_draws(64, 512)
    assert a.min() >= 0.25 and a.max() <= 1 and b.min() >= 0.125 and b.max() <= 0.5
    assert g.min() >= 0.0625 and g.max() <= 0.25
    mh, mm = DFO("D5", GRAPH), DFO("D5-mean", GRAPH)
    assert torch.allclose(mm.alpha, torch.full((64,), float(mh.alpha.mean())))
    assert torch.allclose(mm.beta, mm.beta[0].expand(512)) and mh.beta.std() > 0.05
    assert DFO("D5-alpha", GRAPH).beta.eq(0.5).all()


def test_locality_one_step():
    """From z = 0 a perturbation of unit j's drive reaches only j at step 1, then only j's out-neighbours."""
    torch.manual_seed(0)
    m = DFO("D0", GRAPH)
    X = m.init_state(1)
    u = torch.zeros(1, 41)
    with torch.no_grad():
        Xa, _ = m.step(X, u)
        dz = torch.zeros(1, 64); dz[0, 5] = 0.3
        Xb = (Xa[0] + dz,) + Xa[1:]
        za, _ = m.step(Xa, u)
        zb, _ = m.step(Xb, u)
    moved = set(torch.nonzero((za[0] - zb[0]).abs()[0] > 1e-7).flatten().tolist())
    outs = set(GRAPH.edges[GRAPH.edges[:, 1] == 5, 0].tolist())
    assert moved <= outs | {5} and moved


# ---------------------------------------------------------------- autodiff boundary semantics
def test_torch_maximum_tie_splits_gradient():
    a = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(1.0, requires_grad=True)
    torch.maximum(a, b).backward()
    assert a.grad.item() == 0.5 and b.grad.item() == 0.5


def test_torch_clamp_gradient_at_and_outside_bounds():
    """Measured on the pinned torch: scalar-bound clamp passes gradient 0 AT the bound (not 1); tensor bounds split 0.5."""
    x = torch.tensor([-3.0, -2.0, 0.0, 2.0, 3.0], requires_grad=True)
    torch.clamp(x, -2.0, 2.0).sum().backward()
    assert x.grad.tolist() == [0.0, 0.0, 1.0, 0.0, 0.0]
    y = torch.tensor([-2.0, 2.0], requires_grad=True)
    torch.clamp(y, torch.tensor(-2.0), torch.tensor(2.0)).sum().backward()
    assert y.grad.tolist() == [0.5, 0.5]


def test_pinned_framework():
    assert torch.__version__.startswith("2.15"), "autodiff boundary tests are pinned to torch 2.15; re-verify"


# ---------------------------------------------------------------- arithmetic stated in the spec
def test_memory_arithmetic():
    assert 64 * 140 * 1152 * 4 == 41_287_680 and abs(41_287_680 / 2 ** 20 - 39.375) < 1e-9
    assert 64 * 140 * 512 * 8 * 4 == 146_800_640 and 146_800_640 / 2 ** 20 == 140.0
    assert 64 * 140 * 512 * 4 / 2 ** 20 == 17.5                         # one saved (B, L, E) FP32 tensor
    assert int(0.10 * 512) == 51


def test_weight_scale_arithmetic():
    sd = 0.5 / math.sqrt(8)
    assert abs(sd - 0.1768) < 1e-4 and abs(sd ** 2 - 0.03125) < 1e-12 and abs(math.sqrt(8 * sd ** 2) - 0.5) < 1e-12


def test_power_claims():
    assert 0.79 < ST.paired_t_power(10, 1.0, 1.0) < 0.82
    assert ST.smallest_n(0.05, 0.05) == 10
    assert ST.smallest_n(0.05, 0.06) > 10                    # SD 0.06 already needs more than ten seeds
    assert ST.joint_power(10, 0.05, 0.05, sims=40_000) <= 0.5


def test_gate_examples():
    ok, (mu, lo, hi) = ST.gate_pass([0.048 + 0.066 * s for s in np.linspace(-1, 1, 10)])
    assert not ok and mu < 0.05 and lo > 0


# ---------------------------------------------------------------- learning smoke
def test_d0_loss_falls_two_token():
    torch.manual_seed(0)
    m = DFO("D0", GRAPH)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    rng = T.stream("train", 100)
    losses = []
    for _ in range(40):
        u, mk, y = _t(T.selection_batch(rng, 32, Ps=(2,), Ds=(0,), queries=1, binding="two_token"))
        loss = answer_loss(m(u, mk), y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-5:]) < np.mean(losses[:5])
