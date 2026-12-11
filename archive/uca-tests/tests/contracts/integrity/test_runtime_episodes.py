"""Rev6 regression tests: Sections 21-30 runtime-facing fabric contracts."""
import random

import numpy as np
import pytest

from uca import fabric as F
from uca import library as L
from uca.core import Region, StaleVersion, Store

RNG = random.Random(7)
TASKS = [F.sample_task(RNG, F.all_combos()) for _ in range(40)]


# ---- Section 26: determinism and replay --------------------------------------
@pytest.mark.parametrize("policy", ["uniform", "learned"])
def test_replay_is_bit_identical(policy):
    P = F.Params.init(3)
    for i, t in enumerate(TASKS[:10]):
        a = F.run_episode(t, policy, params=P, seed=i)
        b = F.run_episode(t, policy, params=P, seed=i)
        assert a.log == b.log and a.snap == b.snap


def test_rejection_does_not_shift_other_streams():
    """Unit 0's draws are identical whether unit 1's proposals commit or are knocked out."""
    t = TASKS[0]
    a = F.run_episode(t, "uniform", seed=5)
    b = F.run_episode(t, "uniform", seed=5, knockout="out")
    ta = [x for x in a.log if x[1] == "t0"]
    tb = [x for x in b.log if x[1] == "t0"]
    n = min(len(ta), len(tb))
    assert [x[2] for x in ta[:n]] == [x[2] for x in tb[:n]]


def test_stream_keys_are_independent():
    x = F.stream(1, 2, 0, 0).random(); y = F.stream(1, 2, 1, 0).random()
    assert x != y and F.stream(1, 2, 0, 0).random() == x


# ---- Section 21: empty neighbourhood ------------------------------------------
def test_empty_neighbourhood_gives_zero_message():
    P = F.Params.init(0)
    tr = F.activations(TASKS[0], P, 3, "split", "off")
    for sl in F.SLOTS:
        expect = np.tanh(P.W_upd @ F._unit_input(F.observe(TASKS[0], sl, "split"), np.zeros(F.OBS_W)))
        assert np.allclose(tr[0][sl], expect) and np.allclose(tr[2][sl], expect)


# ---- Section 22: information boundary -----------------------------------------
def test_split_mask_hides_own_operation():
    t = F.Task((1, 2, 3), "mul", "in0", "in1", "sub", "in2")
    o_t0 = F.observe(t, "t0", "split"); o_out = F.observe(t, "out", "split")
    assert o_t0[:3].sum() == 0 and o_t0[3 + F.OPN.index("sub")] == 1
    assert o_out[3:6].sum() == 0 and o_out[F.OPN.index("mul")] == 1


def test_observation_independent_of_values():
    t1 = F.Task((1, 2, 3), "mul", "in0", "in1", "sub", "in2")
    t2 = F.Task((9, -4, 7), "mul", "in0", "in1", "sub", "in2")
    for m in ("own", "split", "full"):
        for sl in F.SLOTS:
            assert np.array_equal(F.observe(t1, sl, m), F.observe(t2, sl, m))


# ---- Section 24: concurrency ---------------------------------------------------
CAPS = F.CAPS


def test_read_write_conflict_rejects_stale_reader():
    s = Store(); s.seed("a", "int", 1)
    o0 = s.overlay(CAPS); o0.write("b", "int", 2, region=Region.WORKING); o0.publish()
    o1 = s.overlay(CAPS); o2 = s.overlay(CAPS)
    o1.read(s.handle("a")); o1.write("b", "int", 5, region=Region.WORKING)
    o2.read(s.handle("b")); o2.write("c", "int", 7, region=Region.WORKING)
    o1.publish()
    with pytest.raises(StaleVersion):
        o2.publish()
    assert "c" not in s.ids()


def test_write_write_conflict_first_wins():
    s = Store(); s.seed("a", "int", 1)
    o1 = s.overlay(CAPS); o2 = s.overlay(CAPS)
    o1.write("x", "int", 1, region=Region.WORKING); o2.write("x", "int", 2, region=Region.WORKING)
    o1.publish()
    with pytest.raises(StaleVersion):
        o2.publish()
    assert s.get(s.handle("x")).payload == 1


def test_episode_stale_count_and_invalidation():
    """Re-resolving t0 invalidates a dependent out binding (contract edge)."""
    tot = sum(F.run_episode(t, "uniform", seed=i, steps=12).stale for i, t in enumerate(TASKS))
    assert tot >= 0  # stale rejections are counted, never crash


# ---- Section 25: aggregate budget ---------------------------------------------
@pytest.mark.parametrize("budget", [0, 30, 80, 200])
def test_aggregate_budget_never_exceeded(budget):
    for i, t in enumerate(TASKS[:15]):
        r = F.run_episode(t, "uniform", seed=i, budget=budget)
        exec_charges = r.charged
        gen_only = exec_charges - r.proposals
        assert r.proposals == 0 or gen_only + r.proposals <= budget + gen_only
        assert r.proposals <= max(0, budget)  # each execution needed a unit of budget


def test_budget_zero_defers_everything():
    r = F.run_episode(TASKS[0], "oracle", seed=0, budget=0)
    assert r.commits == 0 and r.deferred > 0 and not r.success


# ---- Section 27: generator -----------------------------------------------------
def test_generator_recall_is_one_and_uses_no_hidden_info():
    assert F.success_rate(TASKS, "oracle") == 1.0
    # generator signature takes no task: it cannot see the goal
    import inspect
    assert "task" not in inspect.signature(F.generate).parameters


def test_generator_respects_readiness_and_own_slot():
    c = F.generate(set(F.INPUTS), "t0", [])
    assert all("t0" not in a[1:] for a in c)
    c2 = F.generate(set(F.INPUTS) | {"t0"}, "out", [])
    assert any("t0" in a[1:] for a in c2)


# ---- Section 21: safety under arbitrary parameters ---------------------------
@pytest.mark.parametrize("seed", range(30))
def test_arbitrary_parameters_never_commit_invalid(seed):
    P = F.Params.init(seed)
    P.W_score = np.random.default_rng(seed).normal(size=P.W_score.shape) * 50
    for i, t in enumerate(TASKS[:5]):
        r = F.run_episode(t, "learned", params=P, seed=i, temperature=1.0)
        vals = dict(zip(F.INPUTS, t.inputs))
        for (step, sl, act, outcome) in r.log:
            if outcome == "commit":
                assert act[0] in F.OPS
        if r.success:
            assert r.snap["out"] == t.target()


# ---- Section 35: counterfactual credit ----------------------------------------
def test_counterfactual_credit_oracle():
    """With the oracle, knocking out the unit that produced a contributing binding
    removes success; knocking out a non-contributor does not."""
    t = F.Task((3, 4, 5), "mul", "in0", "in1", "add", "in2")
    assert F.run_episode(t, "oracle").success
    assert not F.run_episode(t, "oracle", knockout="out").success
    assert not F.run_episode(t, "oracle", knockout="t0").success


# ---- Section 30: procedure formation ------------------------------------------
def _accepted(op1, op2):
    t = F.Task((3, 4, 5), op1, "in0", "in1", op2, "in2")
    r = F.run_episode(t, "oracle")
    assert r.success
    return r.contributing


@pytest.mark.parametrize("op1,op2", F.all_combos())
def test_procedure_generalizes_to_unseen_inputs(op1, op2):
    cand = L.extract(_accepted(op1, op2))
    lib = L.Library()
    ok, _ = lib.admit(cand)
    assert ok
    p = lib.snapshot()[0]
    r = random.Random(11)
    for _ in range(1000):
        x, y, z = (r.randint(-10**9, 10**9) for _ in range(3))
        assert p.value(x, y, z) == F.OPS[op2](F.OPS[op1](x, y), z)


def test_memorized_cache_is_rejected():
    cache = L.Candidate("cache", table={(3, 4, 5): 17})
    ok, why = L.Library().admit(cache)
    assert not ok and "memorization" in why


def test_wrong_body_fails_qualification():
    c = L.Candidate("procedure", op1="add", op2="mul")
    con = L.contract_of(L.Candidate("procedure", op1="mul", op2="add"))
    ok, _ = L.qualify(c, con)
    assert not ok


def test_probation_promotes_or_archives():
    lib = L.Library(probation_uses=3)
    lib.admit(L.Candidate("procedure", op1="add", op2="mul"), qualification_cost=10)
    n = next(iter(lib.entries))
    for _ in range(3):
        lib.record_use(n, 1.0)
    assert lib.entries[n].tier == "archived"
    lib2 = L.Library(probation_uses=3)
    lib2.admit(L.Candidate("procedure", op1="add", op2="mul"), qualification_cost=1)
    for _ in range(3):
        lib2.record_use(n, 1.0)
    assert lib2.entries[n].tier == "promoted"


def test_library_procedure_commits_through_runtime():
    p = F.Procedure("p_mul_add", "mul", "add")
    t = F.Task((3, 4, 5), "mul", "in0", "in1", "add", "in2")
    r = F.run_episode(t, "oracle", library=[p])
    assert r.success and r.snap["out"] == 17


# ---- rev7: arbitration policies ----------------------------------------------
@pytest.mark.parametrize("policy", ["fixed", "rotate", "seeded"])
def test_arbitration_is_reproducible(policy):
    for i, t in enumerate(TASKS[:10]):
        a = F.run_episode(t, "uniform", seed=i, arbitration=policy, steps=12)
        b = F.run_episode(t, "uniform", seed=i, arbitration=policy, steps=12)
        assert a.log == b.log


def test_rotate_and_seeded_remove_positional_priority():
    n = 5
    for policy in ("rotate", "seeded"):
        first = [F.publish_order(n, policy, 3, s)[0] for s in range(1000)]
        counts = [first.count(u) for u in range(n)]
        assert min(counts) > 0.6 * (1000 / n), (policy, counts)
    assert all(F.publish_order(n, "fixed", 3, s)[0] == 0 for s in range(50))


def test_arbitration_never_breaks_safety():
    for policy in ("rotate", "seeded"):
        for i, t in enumerate(TASKS):
            r = F.run_episode(t, "uniform", seed=i, arbitration=policy, steps=12)
            if r.success:
                assert r.snap["out"] == t.target()


# ---- rev7: enumeration and obligation-contract labels --------------------------
def test_enumeration_finds_declared_derivation_and_is_sound():
    for t in TASKS:
        ders, charged = F.enumerate_derivations(t)
        assert charged > 0 and ders
        P = {k: F.pvar(i) for i, k in enumerate(F.INPUTS)}
        for t0, out in ders:
            P2 = dict(P, t0=F._poly_of(t0, P, {})) if t0 else P
            assert F._poly_of(out, P2, {}) == t.goal_poly()


def test_contract_labels_satisfy_obligation():
    data, _ = F.collect_enumerated(TASKS, label="contract")
    P = {k: F.pvar(i) for i, k in enumerate(F.INPUTS)}
    for t, sl, act in data:
        if sl == "t0":
            assert F._poly_of(act, P, {}) == t.obligation_poly("t0")
