"""rdm/core.py: parity with rdm/medium.py, exactness of the now-key operations, and the no-oracle contract."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rdm.core import CORE_ARMS, build_core  # noqa: E402
from rdm.medium import build  # noqa: E402
from rdm.tasks import OUT, SUITE, VOCAB  # noqa: E402

PAIRS = [("N0", "A2"), ("N1", "A2Gl"), ("N1u", "A2Nrl"), ("N1o", "A2G"), ("N0b", "P0")]


def _pair(core_arm, med_arm, seed=0):
    torch.manual_seed(seed)
    med = build(med_arm, VOCAB, OUT, 64)
    with torch.no_grad():                        # make the now-gate and the slot non-trivial
        for n, p in med.named_parameters():
            if n.startswith("ng_"):
                p.normal_(0, 0.3)
    core = build_core(core_arm, VOCAB, OUT, 64).load_medium(med.state_dict())
    return core, med


def _batch(task="reselectmix", n=16, seed=3):
    x, y, *_ = SUITE[task][0](n, torch.Generator().manual_seed(seed))
    return x, y


@pytest.mark.parametrize("core_arm,med_arm", PAIRS)
def test_forward_and_gradient_parity(core_arm, med_arm):
    core, med = _pair(core_arm, med_arm)
    x, y = _batch()
    yc, ym = core(x), med(x)
    assert torch.allclose(yc, ym, atol=1e-5), (yc - ym).abs().max()
    torch.nn.functional.cross_entropy(yc, y).backward()
    torch.nn.functional.cross_entropy(ym, y).backward()
    gm = dict(med.named_parameters())
    for n, p in core.named_parameters():
        if p.grad is None or gm[n].grad is None:          # unused in this arm (now_eta_raw when gated)
            assert p.grad is None and gm[n].grad is None, n
            continue
        assert torch.allclose(p.grad, gm[n].grad, atol=1e-4, rtol=1e-3), n


def test_fade_parity():
    core, med = _pair("N1", "A2Gl")
    core.now_fade = med.now_fade = 0.4
    x, _ = _batch()
    assert torch.allclose(core(x), med(x), atol=1e-5)


def test_state_is_sparse():
    core = build_core("N1", VOCAB, OUT, 64)
    _, (z, S, _, _) = core(_batch()[0], return_state=True)
    assert S.shape == (16, 64, 8) and core.state_reals() == 64 + 512


def test_slot_set_is_exact():
    core = build_core("N1", VOCAB, OUT, 64)
    S = torch.randn(4, 64, 8) * 0.1
    tgt = torch.randn(4, 64)
    assert torch.allclose(core.slot(core.slot_set(S, tgt)), tgt, atol=1e-5)


def test_gated_write_overwrites_and_holds():
    """rho -> 1, gate 1: the slot equals the new state after one step; gate 0: the slot only decays."""
    core = build_core("N1o", VOCAB, OUT, 64)
    with torch.no_grad():
        core.now_rate_raw.fill_(30.0); core.lam_raw.fill_(30.0); core.eta_raw.fill_(-30.0)
    z = torch.randn(2, 64) * 0.5
    S = torch.randn(2, 64, 8) * 0.1
    d = torch.randn(2, 64)
    z1, S1, _, _ = core.step((z, S, None, None), d, rel=torch.ones(2))
    assert torch.allclose(core.slot(S1), z1, atol=1e-4)
    _, S2, _, _ = core.step((z, S, None, None), d, rel=torch.zeros(2))
    assert torch.allclose(core.slot(S2), core.slot(S), atol=1e-4)


def test_no_oracle_at_evaluation():
    """A learned-gate arm must give the same output whatever the oracle window says once fading is off."""
    core = build_core("N1", VOCAB, OUT, 64)
    x, _ = _batch()
    hook_a = lambda t, st: (st, {"rel": torch.ones(x.shape[0])})
    hook_b = lambda t, st: (st, {"rel": torch.zeros(x.shape[0])})
    assert core.now_fade is None
    assert torch.allclose(core(x, hook=hook_a), core(x, hook=hook_b))


def test_registry_builds():
    for arm in CORE_ARMS:
        y = build_core(arm, VOCAB, OUT, 64)(_batch(n=4)[0])
        assert y.shape == (4, OUT) and torch.isfinite(y).all()


def test_flops_and_tasks():
    from rdm.tasks import bindperm1, bindperm2, compose_errors
    from rdm.tasks_base import PERMS
    assert build_core("N1", VOCAB, OUT, 64).flops_per_step() > build_core("N0", VOCAB, OUT, 64).flops_per_step() > 0
    g = torch.Generator().manual_seed(0)
    x, y, _ = bindperm2(200, 2, g, True)
    e = compose_errors(x, y)
    assert e["correct"] == 1.0 and abs(sum(e.values()) - 1.0) < 1e-6
    x1, y1, _ = bindperm1(50, 2, g)
    v = x1[:, 1:4:2][torch.arange(50), (x1[:, 0:4:2] == x1[:, 5][:, None]).float().argmax(1)]
    assert torch.equal(y1, PERMS[x1[:, -1] - 18, v])
    for k in ("composemix", "unifiedmix", "distractPDmix", "reselectDmix", "bindperm1g"):
        xx, yy, *_ = SUITE[k][0](8, g)
        assert xx.shape[0] == 8 and yy.max() < OUT


def test_intermediate_transplant_runs():
    from rdm import probes
    rows = probes.intermediate_transplant(build_core("N1", VOCAB, OUT, 64), 0, n=120)
    assert {r["carrier"] for r in rows} == {"full", "z", "slot"}
    assert all(0 <= r["same_acc"] <= 1 for r in rows)


def test_protected_write_leaves_slot_unmoved():
    """N1p: with the now-write off, one step of ordinary plasticity must not change the slot (up to retention)."""
    torch.manual_seed(0)
    m = build_core("N1p", VOCAB, OUT, 64)
    with torch.no_grad():
        m.lam_raw.fill_(30.0)                      # retention ~1, so only the write could move the slot
        z, S, _, _ = m.init_state(4)
        z = torch.randn(4, 64).tanh(); S = torch.randn(4, 64, 8) * 0.1
        d = m.E[torch.randint(0, 8, (4,))]
        h0 = m.slot(S)
        _, S1, _, _ = m.step((z, S, None, None), d, now_write=False)
        assert torch.allclose(m.slot(S1), h0, atol=1e-5)
        m2 = build_core("N1", VOCAB, OUT, 64); m2.load_state_dict(m.state_dict())
        _, S2, _, _ = m2.step((z, S, None, None), d, now_write=False)
        assert (m2.slot(S2) - h0).abs().max() > 1e-3      # the unprotected write does move it


def test_reserved_held_split_is_disjoint_and_used():
    import importlib, os
    import rdm.tasks as T
    assert not (T.HELD_DEV & T.HELD_CONF) and len(T.HELD_CONF) == 4
    os.environ["NAGARE_HELD"] = "conf"
    try:
        T2 = importlib.reload(T)
        assert T2.HELD == T2.HELD_CONF
        x, y, _ = T2.bindperm2(64, 2, torch.Generator().manual_seed(0), True)
        isop = (x >= T2.OP0) & (x < T2.OP0 + 4)
        ops = torch.where(isop, torch.arange(x.shape[1])[None].expand_as(x), -1).topk(2, 1).values
        pairs = {(int(x[i, ops[i, 1]] - T2.OP0), int(x[i, ops[i, 0]] - T2.OP0)) for i in range(x.shape[0])}
        assert pairs <= T2.HELD_CONF
    finally:
        del os.environ["NAGARE_HELD"]
        importlib.reload(T)


def test_forward_seq_matches_forward():
    """Benchmark tagging path: the last per-step logit equals forward() with no think step (no teacher)."""
    torch.manual_seed(0)
    m = build_core("N1s", VOCAB, OUT, 64)
    x = torch.randint(0, VOCAB, (4, 12))
    with torch.no_grad():
        assert torch.allclose(m.forward_seq(x)[:, -1], m(x, think=0), atol=1e-6)


def test_dyn_gates_start_as_static_law():
    """N4 at init: lambda_t = lambda and eta_t = eta * sigma(4) ~ 0.982 eta, so it starts within 2% of N1s."""
    torch.manual_seed(0)
    m4 = build_core("N4", VOCAB, OUT, 64)
    torch.manual_seed(0)
    m1 = build_core("N1s", VOCAB, OUT, 64)
    sd = {k: v for k, v in m4.state_dict().items() if not k.startswith("dw_")}
    m1.load_state_dict(sd)
    x = torch.randint(0, VOCAB, (4, 12))
    with torch.no_grad():
        assert (m4(x) - m1(x)).abs().max() < 0.05
        m4.dw_eb.fill_(50.0)
        assert torch.allclose(m4(x), m1(x), atol=1e-5)


def test_bilinear_starts_inert_and_read_gate_defaults():
    """N6s at init: bl_o = 0, so the bilinear term adds nothing; the read gate starts at sigma(-2) like the write gate,
    so N6s equals N1s whose read factor (1 - g) uses the same initial gate."""
    torch.manual_seed(0)
    m6 = build_core("N6s", VOCAB, OUT, 64)
    torch.manual_seed(0)
    m1 = build_core("N1s", VOCAB, OUT, 64)
    m1.load_state_dict({k: v for k, v in m6.state_dict().items() if not k.startswith(("bl_", "rg_"))})
    x = torch.randint(0, VOCAB, (4, 12))
    with torch.no_grad():
        assert torch.allclose(m6(x), m1(x), atol=1e-6)
        m6.bl_o.normal_()
        assert (m6(x) - m1(x)).abs().max() > 1e-3


def test_key_only_arm_and_state_accounting():
    """N1k is N1s with the input key and nothing else (no dyn); input-keyed arms carry d_{t-1} as state."""
    m1k, m5k, m1s = (build_core(a, VOCAB, OUT, 128) for a in ("N1k", "N5k", "N1s"))
    assert m1k.key == "input" and not m1k.dyn and m1k.recommit == "symbol"
    assert m5k.key == "input" and m5k.dyn
    assert m1s.key == "state" and not m1s.dyn
    assert m1s.state_reals() == 128 + 128 * 8
    assert m1k.state_reals() == 128 + 128 * 8 + 128 == 1280
    assert m5k.flops_per_step() > m1k.flops_per_step() > 0


def test_confirmatory_seed_refuses_without_reserved_split(tmp_path):
    import subprocess, sys as _s, os as _o
    env = dict(_o.environ, NAGARE_HELD="dev")
    r = subprocess.run([_s.executable, "experiments/unified.py", "N1k", "200", "singleT", "2500", "6000"],
                       cwd=str(Path(__file__).resolve().parents[1]), env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "NAGARE_HELD=conf" in (r.stderr + r.stdout)
    env = dict(_o.environ, NAGARE_HELD="conf", NAGARE_PREREG=str(tmp_path / "missing.md"))
    r = subprocess.run([_s.executable, "experiments/unified.py", "N1k", "200", "singleT", "2500", "6000"],
                       cwd=str(Path(__file__).resolve().parents[1]), env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "code hash" in (r.stderr + r.stdout)


def test_dyn_split_arms():
    e, l = build_core("N5ke", VOCAB, OUT, 64), build_core("N5kl", VOCAB, OUT, 64)
    assert e.dyn == "eta" and l.dyn == "lam" and e.key == l.key == "input"
    x = torch.randint(0, VOCAB, (2, 10))
    with torch.no_grad():
        assert torch.isfinite(e(x)).all() and torch.isfinite(l(x)).all()


def test_sparse_key_keeps_a_units():
    m = build_core("N7", VOCAB, OUT, 64)
    v = torch.randn(3, 64)
    k = m._sparse(v)
    assert ((k != 0).sum(-1) == 4).all() and torch.equal(k[k != 0], v[k != 0])
    with torch.no_grad():
        assert torch.isfinite(m(torch.randint(0, VOCAB, (2, 10)))).all()


def test_rls_ridge_loop_and_model_smoke():
    m = build_core("N8", VOCAB, OUT, 32)
    assert m.state_reals() == 32 + 32 * m.deg + 32 + 32 * m.deg ** 2
    # Unmodified ridge RLS equals batch ridge, not exact interpolation at finite ridge.
    torch.manual_seed(928)
    k = m.deg
    A = torch.randn(k, k, dtype=torch.float64)
    Pm = torch.eye(k, dtype=torch.float64) / 0.01
    s = torch.zeros(k, dtype=torch.float64)
    v = torch.randn(k, dtype=torch.float64)
    for j in range(k):
        a = A[j]; Pa = Pm @ a; g = Pa / (1 + a @ Pa)
        s = s + (v[j] - s @ a) * g; Pm = Pm - torch.outer(g, Pa)
    expected = torch.linalg.solve(A.T @ A + .01 * torch.eye(k, dtype=torch.float64), A.T @ v)
    torch.testing.assert_close(s, expected, atol=1e-10, rtol=1e-10)
    with torch.no_grad():
        assert torch.isfinite(m(torch.randint(0, VOCAB, (2, 10)))).all()
