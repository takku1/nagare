"""Phase 3 + runtime invariants (S6, S7, S9, S10, S12, S14, S15, S16.4)."""
import math
import random
from fractions import Fraction

import numpy as np
import pytest

from uca import certs
from uca.runtime import Action, CapExceeded, Ledger, Meter, Runtime, softmax_legal


# ---- S9 decision threshold -------------------------------------------------
def test_decision_threshold_strict_gt():
    assert certs.decide_strict_gt(0.8, 1.2, 0.7) is True
    assert certs.decide_strict_gt(0.1, 0.7, 0.7) is False  # equality certifies false
    assert certs.decide_strict_gt(0.6, 0.8, 0.7) is None


# ---- S9 cluster merge radius ------------------------------------------------
def test_merge_radius_is_sound():
    rng = np.random.default_rng(0)
    d = lambda a, b: float(np.linalg.norm(a - b))
    for _ in range(300):
        A = rng.normal(size=(20, 3)); B = rng.normal(size=(20, 3)) + 2
        zA, zB = A.mean(0), B.mean(0)
        eA = max(d(p, zA) for p in A); eB = max(d(p, zB) for p in B)
        z = rng.normal(size=3)
        e = certs.merge_radius(eA, zA, eB, zB, z, d)
        assert max(d(p, z) for p in np.vstack([A, B])) <= e + 1e-12


# ---- S9 error composition registry -----------------------------------------
def test_composition_and_unknown_rule():
    R = certs.Registry()
    R.add("conv", certs.ErrorRule("abs", 1.0, 0.1))
    R.add("scale", certs.ErrorRule("abs", 2.0, 0.0))
    v, E = R.compose(["conv", "scale", "conv"], "abs")
    assert v == "valid" and math.isclose(E, (0.1 * 2) + 0.1)
    assert R.compose(["conv", "missing"], "abs") == ("unknown", None)


def test_repeated_lossy_merges_cannot_reset_error():
    R = certs.Registry(); R.add("lossy", certs.ErrorRule("abs", 1.0, 0.05))
    errs = [R.compose(["lossy"] * k, "abs")[1] for k in range(1, 10)]
    assert all(b > a for a, b in zip(errs, errs[1:]))


# ---- S9 matvec bound ----------------------------------------------------------
def test_matvec_bound_sound():
    rng = np.random.default_rng(1)
    for _ in range(500):
        n = rng.integers(2, 10)
        A = rng.normal(size=(n, n)); Ah = A + 0.1 * rng.normal(size=(n, n))
        x = rng.normal(size=n); xh = x + 0.1 * rng.normal(size=n)
        assert np.linalg.norm(A @ x - Ah @ xh) <= certs.matvec_bound(A, Ah, x, xh) + 1e-12


# ---- S15 worked example, exactly ------------------------------------------------
def test_section15_rational_example():
    r = certs.section15_rational_example()
    assert r["eA"] == Fraction(1, 10)
    assert r["bound_holds"] and r["decision_certified"] and r["true_decision"]


def test_solve_bound_requires_positive_m():
    with pytest.raises(ValueError):
        certs.solve_bound(0, 0.1, 1, 0)


# ---- S15 certified chain soundness: never a wrong certified decision -------------
@pytest.mark.parametrize("tail,refine,min_rate", [(0.2, 0, 0.0), (0.05, 0, 0.0), (0.05, 10, 0.9),
                                                   (0.01, 3, 0.9), (0.2, 10, 0.0)])
def test_certified_chain_never_wrong(tail, refine, min_rate):
    rng = np.random.default_rng(2)
    wrong = certified = 0
    for _ in range(400):
        n = 12
        Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        lam = np.sort(rng.uniform(0, 5, n))[::-1]
        lam[4:] *= tail
        A = 0.5 * np.eye(n) + (Q * lam) @ Q.T
        A = (A + A.T) / 2
        b = rng.normal(size=n); c = rng.normal(size=n)
        x = np.linalg.solve(A, b)
        t = float(c @ x) + rng.normal() * 0.5
        res = certs.certified_decision_chain(A, b, k=4, delta=0.5, c=c, t=t, refine=refine)
        if res.decision is not None:
            certified += 1
            wrong += res.decision != (float(c @ x) > t)
    assert wrong == 0                    # soundness: no wrong certified decision, ever
    assert certified / 400 >= min_rate   # usefulness where refinement is available


# ---- S10 reuse economics ----------------------------------------------------------
def test_reuse_break_even():
    assert certs.reuse_break_even_N(100, 10, 5, 1) == 28  # 28*4=112 > 110
    assert certs.reuse_break_even_N(100, 10, 1, 1) is None
    assert certs.reuse_pays(100, 10, [5] * 28, [1] * 28)
    assert not certs.reuse_pays(100, 10, [5] * 27, [1] * 27)


# ---- S16.4 reclassification invariance ---------------------------------------
def test_break_even_sign_invariant_under_reclassification():
    rng = random.Random(9)
    for _ in range(2000):
        pD, oD, pE, oE = (rng.randint(0, 100) for _ in range(4))
        f = rng.random()
        xD, xE = f * oD, f * oE
        assert certs.break_even(pD, oD, pE, oE) == certs.break_even(pD + xD, oD - xD, pE + xE, oE - xE) \
            or abs((pD - pE) - (oE - oD)) < 1e-9


# ---- S7 legal-subset softmax --------------------------------------------------
def test_softmax_only_over_legal_subset():
    pi = softmax_legal({"a": 5.0, "b": 1.0, "c": 100.0}, {"a", "b"})
    assert set(pi) == {"a", "b"} and math.isclose(sum(pi.values()), 1)
    assert softmax_legal({"a": 1.0}, set()) == {}
    with pytest.raises(ValueError):
        softmax_legal({"a": 1.0}, {"a"}, T=0)


# ---- S10/S12/S14 runtime fuzz: invariants under adversarial budgets ------------
def _episode(seed):
    rng = random.Random(seed)
    budget = rng.randint(5, 80)
    protected = rng.randint(1, min(5, budget))

    def mk(i):
        true_cost = rng.randint(0, 15)
        est = max(1, true_cost + rng.randint(-5, 5))  # predictions can lie
        ok = rng.random() < 0.7

        def run(state, m):
            for _ in range(true_cost):
                m.charge(1)
            ns = dict(state); ns["v"] = state.get("v", 0) + (1 if ok else -100)
            return ns
        return Action(f"a{i}", est, run)

    acts = [mk(i) for i in range(rng.randint(0, 8))]
    rt = Runtime(budget=budget, protected=protected, T_max=rng.randint(1, 30), k_cap=rng.randint(1, 8),
                 gen_cost=rng.randint(1, 4),
                 verify=lambda old, new: "valid" if new.get("v", 0) >= old.get("v", 0) else "invalid",
                 objective=lambda s: ("Exact" if s.get("v", 0) >= 3 else "Partial" if s.get("v", 0) > 0 else None),
                 scorer=lambda s, a: rng.random(), seed=seed, greedy=rng.random() < .5)
    return rt, rt.run({"v": 0}, lambda s: acts), budget, protected


@pytest.mark.parametrize("seed", range(3000))
def test_runtime_invariants(seed):
    rt, res, budget, protected = _episode(seed)
    L = res.ledger
    assert L.spent <= budget                                   # never over budget
    assert L.reserved == 0                                     # all reservations released
    assert L.spent == sum(e[1] for e in L.entries)             # debit exactly once
    assert L.spent == L.productive + L.overhead                # exclusive partition
    assert ("terminal", min(1, protected), "overhead") in L.entries  # terminal ran from protected capacity
    assert res.iterations <= rt.T_max
    if res.status != "Abstained":
        assert res.y["v"] > 0                                  # terminal claim matches its state
    assert all(e[2] != "productive" or e[0] not in ("generate", "terminal") for e in L.entries)


def test_meter_enforces_cap_not_prediction():
    m = Meter(3)
    m.charge(3)
    with pytest.raises(CapExceeded):
        m.charge(1)
    assert m.used == 3


def test_ledger_never_borrows_protected():
    L = Ledger(10, 4)
    assert not L.reserve(7) and L.reserve(6) and not L.reserve(1)


def test_rejected_attempts_consume_resources():
    def bad(state, m):
        m.charge(5); return {"v": -1}
    rt = Runtime(budget=50, protected=1, T_max=10, k_cap=4, gen_cost=1,
                 verify=lambda o, n: "valid" if n["v"] >= 0 else "invalid",
                 objective=lambda s: None, scorer=lambda s, a: 0.0, retry_limit=2)
    res = rt.run({"v": 0}, lambda s: [Action("bad", 5, bad)])
    assert res.status == "Abstained" and res.y is None
    assert res.ledger.overhead >= 10 and res.reason == "no_legal_action"  # masked after 2 retries


def test_cap_exceeded_discards_overlay():
    def liar(state, m):
        for _ in range(100):
            m.charge(1)
        return {"v": 99}
    rt = Runtime(budget=40, protected=1, T_max=3, k_cap=2, gen_cost=1,
                 verify=lambda o, n: "valid", objective=lambda s: "Exact" if s["v"] == 99 else None,
                 scorer=lambda s, a: 0.0)
    res = rt.run({"v": 0}, lambda s: [Action("liar", 2, liar)])
    assert res.status == "Abstained"
    assert all(r[2] in ("CAP_EXCEEDED", "no_legal") for r in res.log)


def test_late_rejection_does_not_downgrade_qualified_result():
    seq = iter([1, -5])
    def step(state, m):
        m.charge(1); ns = dict(state); ns["v"] = state["v"] + next(seq, -5); return ns
    rt = Runtime(budget=50, protected=1, T_max=5, k_cap=1, gen_cost=1,
                 verify=lambda o, n: "valid" if n["v"] >= o["v"] else "invalid",
                 objective=lambda s: "Partial" if s["v"] > 0 else None, scorer=lambda s, a: 0.0)
    res = rt.run({"v": 0}, lambda s: [Action("s", 1, step)])
    assert res.status == "Partial" and res.y["v"] == 1
