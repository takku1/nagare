"""rev5 amendments R1-R10 (see docs/archive/2026-12-09-uca-rev4-rev8/specs/unified-computational-architecture-rev5.md, Section 0)."""
import random
from fractions import Fraction

import numpy as np
import pytest

from uca import certs, substrate as S
from uca.measures import FiniteMeasure, tv, uniform
from uca.rev5 import (Cost, Limit, Prov, ProvenanceError, Ratchet, Tier, calibration_ok, claimable,
                      dispatch, select_representation)


# ---- R1 ---------------------------------------------------------------------
def test_R1_residue_mod8_suffices_for_3x_but_not_5x():
    mu = uniform(240)
    for a, need in [(3, 8), (5, 24)]:
        direct = mu.pushforward(lambda x: (a * x + 5) % 24).w
        via8 = mu.pushforward(lambda x: x % 8).pushforward(lambda r: (a * r + 5) % 24).w
        assert (direct == via8) == (need == 8)


# ---- R2 tight reweighting constant (proved in rev5 Section 9) -----------------
def test_R2_tight_constant_holds_exactly():
    rng = random.Random(21)
    worst = Fraction(0)
    for _ in range(3000):
        n = rng.randint(2, 6)
        g = {i: Fraction(rng.randint(1, 40)) for i in range(n)}
        def rnd():
            w = [rng.randint(0, 9) for _ in range(n)]
            w[0] += sum(w) == 0
            return FiniteMeasure({i: Fraction(w[i], sum(w)) for i in range(n)})
        mu, nu = rnd(), rnd()
        d = tv(mu, nu)
        if d == 0:
            continue
        lhs = tv(mu.reweight(g.get), nu.reweight(g.get))
        tight = certs.reweight_tv_constant(mu.w, g)
        assert lhs <= tight * d                                   # exact rational check
        assert tight <= certs.reweight_tv_constant(mu.w, g, tight=False)
        worst = max(worst, lhs / (tight * d))
    assert worst > Fraction(1, 2)  # the bound is not vacuous


# ---- R3 refinement contraction certificate -------------------------------------
def _spd(rng, n, tail):
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    lam = np.sort(rng.uniform(0, 5, n))[::-1]; lam[4:] *= tail
    A = 0.5 * np.eye(n) + (Q * lam) @ Q.T
    return (A + A.T) / 2


@pytest.mark.parametrize("tail,delta", [(0.01, 0.5), (0.05, 0.5), (0.1, 1.0), (0.2, 1.0), (0.2, 0.5)])
def test_R3_refinement_sound_and_gated_by_rho(tail, delta):
    rng = np.random.default_rng(3)
    wrong = refined_without_cert = 0
    for _ in range(150):
        A = _spd(rng, 16, tail); b = rng.normal(size=16); c = rng.normal(size=16)
        x = np.linalg.solve(A, b); t = float(c @ x) + rng.normal() * 0.5
        r = certs.certified_decision_chain(A, b, 4, delta, c, t, refine=10)
        if r.decision is not None:
            wrong += r.decision != (float(c @ x) > t)
        if r.steps and not (r.rho is not None and r.rho < 1):
            refined_without_cert += 1
    assert wrong == 0 and refined_without_cert == 0


# ---- R4 strict improvement --------------------------------------------------------
def test_R4_ties_and_mixed_provenance_keep_current():
    cur = Cost(12, Prov.MEASURED)
    assert select_representation(cur, {"fact": Cost(12, Prov.MEASURED)}) is None       # tie
    assert select_representation(cur, {"fact": Cost(5, Prov.DECLARED)}) is None        # wrong level
    assert select_representation(cur, {"a": Cost(11, Prov.MEASURED), "b": Cost(20, Prov.MEASURED)}) == "a"


# ---- R5 cost provenance -------------------------------------------------------------
def test_R5_claims_need_measured_costs_and_models_need_calibration():
    assert claimable(Cost(1, Prov.MEASURED), Cost(2, Prov.MEASURED))
    assert not claimable(Cost(1, Prov.MEASURED), Cost(2, Prov.DECLARED))
    assert calibration_ok([16], [14], tol=0.0)            # conservative overcount ok
    assert not calibration_ok([10], [25], tol=0.5)        # optimistic by 2.5x fails


# ---- R6 enforcement tiers ----------------------------------------------------------
def test_R6_only_enforced_limits_support_hard_cap_claims():
    assert Limit("ops", 10, Tier.ENFORCED).supports_hard_cap_claim()
    for tier in (Tier.BOUNDED, Tier.COOPERATIVE, Tier.MEASURED):
        assert not Limit("wall", 10, tier).supports_hard_cap_claim()


# ---- R7 ratchet ----------------------------------------------------------------------
def test_R7_ratchet_tightens_only_on_accept_and_resets_with_reason():
    r = Ratchet(0.10, "envA")
    assert r.submit(Cost(100, Prov.MEASURED), True, "envA")
    assert r.submit(Cost(80, Prov.MEASURED), True, "envA") and r.reference == 80
    assert not r.submit(Cost(70, Prov.MEASURED), False, "envA") and r.reference == 80  # incorrect
    assert r.submit(Cost(87, Prov.MEASURED), True, "envA") and r.reference == 80        # within 10%
    assert not r.submit(Cost(89, Prov.MEASURED), True, "envA")                          # regression
    with pytest.raises(ProvenanceError):
        r.submit(Cost(1, Prov.DECLARED), True, "envA")
    with pytest.raises(ValueError):
        r.submit(Cost(1, Prov.MEASURED), True, "envB")
    with pytest.raises(ValueError):
        r.reset("envB", " ")
    r.reset("envB", "new machine"); assert r.reference is None


# ---- R8 dispatch gate -----------------------------------------------------------------
def test_R8_dispatch_order():
    called = []
    pol = lambda: called.append(1) or "compact"
    d = dispatch("enumerate", -3.0, 0.5, None, "enumerate", 10, pol)
    assert d.path == "cost_model" and not called
    d = dispatch(None, None, 0.5, 4, "enumerate", 10, pol)
    assert d.path == "default" and d.selection_cost == 0 and not called
    d = dispatch(None, None, 0.5, 1000, "enumerate", 10, pol)
    assert d.path == "policy" and called


# ---- R9 goal-blind verification + Part II safety -----------------------------------------
def test_R9_verifier_signature_is_goal_blind():
    import inspect
    params = inspect.signature(S.goal_blind_verify).parameters
    assert set(params) == {"read_vals", "op", "written"}


@pytest.mark.parametrize("seed", range(60))
def test_partII_safety_under_arbitrary_parameters(seed):
    rng = random.Random(seed)
    task = S.sample_task(rng, S.all_combos())
    for mode, params in [("policy", S.Params.init(seed)), ("uniform", None)]:
        r = S.run_episode(task, mode, params, rng=random.Random(seed), steps=8)
        snap = r["snap"]
        assert tuple(snap[f"in{i}"] for i in range(3)) == task.inputs          # protected inputs
        assert r["commits"] <= r["proposals"]


def test_partII_neural_edges_never_create_math_dependencies():
    task = S.sample_task(random.Random(0), S.all_combos())
    e = S.Edges(neural={("t0", "out"), ("out", "t0"), ("in0", "out")})
    S.run_episode(task, "uniform", None, rng=random.Random(0), edges=e)
    assert not (e.neural & e.math) or all(src in ("in0", "in1", "in2", "t0") for src, _ in e.math)
    assert ("out", "t0") not in e.math   # a neural edge alone never becomes a dependency


# ---- R10 learnability gate (Section 27) --------------------------------------------------
@pytest.mark.slow
def test_R10_learnability_gate_beats_mandatory_controls():
    rng = random.Random(1)
    held = [("sub", "mul"), ("mul", "add"), ("add", "sub")]
    train_c = [c for c in S.all_combos() if c not in held]
    train = [S.sample_task(rng, train_c) for _ in range(200)]
    test = [S.sample_task(rng, held) for _ in range(120)]
    P, n = S.distill(train, seed=0)
    assert n > 100
    def rate(mode, par, T=0.01):
        return sum(S.run_episode(t, mode, par, rng=random.Random(i), temperature=T)["success"]
                   for i, t in enumerate(test)) / len(test)
    trained, untrained, unif = rate("policy", P), rate("policy", S.Params.init(99), 1.0), rate("uniform", None)
    assert trained > 0.5 and trained > 10 * max(untrained, unif, 0.01)
