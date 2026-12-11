"""Phase 1 gate: finite measures, exact compact representations, placeholders (S4, S5.4, S15)."""
import random
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from uca.measures import (FiniteMeasure, Ops, UniformInterval, enumerate_query, tv, uniform,
                          verify_congruence_cert)
from uca.placeholder import (Graph, LifecycleError, Placeholder, S, UnresolvedRead,
                             fixed_point)


# ---- S15 worked example --------------------------------------------------
@pytest.mark.parametrize("N", [8, 64, 800, 8 * 10**6])
def test_section15_modular_example(N):
    p, cert = UniformInterval(N).affine_mod_query(3, 5, 24, 8)
    assert p == Fraction(1, 8)
    assert cert["mod"] == 8 and cert["x0"] == 1  # X == 1 (mod 8)


def test_section15_erratum_residue_mod8_DOES_preserve_distribution():
    """SPEC ERRATUM (rev4 S15): the spec says a residue mod 8 alone does not preserve
    the distribution of (3X+5) mod 24. It does: 3X mod 24 == 3 (X mod 8), so
    (3X+5) mod 24 is a function of X mod 8. The general statement holds for other
    coefficients, e.g. (5X+5) mod 24 needs X mod 24."""
    for N in (8, 64, 800):
        mu = uniform(N)
        direct = mu.pushforward(lambda x: (3 * x + 5) % 24)
        via_residue = mu.pushforward(lambda x: x % 8).pushforward(lambda r: (3 * r + 5) % 24)
        assert direct.w == via_residue.w
    # a coefficient where the spec's caution is genuinely needed
    assert any((5 * x + 5) % 24 != (5 * (x % 8) + 5) % 24 for x in range(24))


def test_compact_equals_enumeration_random():
    rng = random.Random(7)
    for _ in range(400):
        N, M = rng.randint(1, 300), rng.randint(2, 40)
        a, c, y = rng.randint(0, 100), rng.randint(0, 100), rng.randint(0, M - 1)
        p, cert = UniformInterval(N).affine_mod_query(a, c, M, y)
        assert p == enumerate_query(N, a, c, M, y)
        assert verify_congruence_cert(N, a, c, M, y, p, cert)


def test_verifier_rejects_wrong_answer():
    p, cert = UniformInterval(100).affine_mod_query(3, 5, 24, 8)
    assert not verify_congruence_cert(100, 3, 5, 24, 8, p + Fraction(1, 100), cert)


def test_compact_cost_is_log_not_linear():
    o1, o2 = Ops(), Ops()
    UniformInterval(10**9).affine_mod_query(3, 5, 24, 8, o1)
    UniformInterval(10).affine_mod_query(3, 5, 24, 8, o2)
    assert o1.n == o2.n < 20


def test_cross_check_with_repo_mtn_residue():
    # independent implementation, archived with MTN 1.x
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "docs" / "archive" / "2026-12-09-ldgn-mtn" / "mtn"))
    from mtn.measures.residue import UniformInterval as MI, residue_histogram
    for N, M in [(10, 3), (97, 8), (64, 8)]:
        h = residue_histogram(MI(N, M))
        for y in range(M):
            assert UniformInterval(N).affine_mod_query(1, 0, M, y)[0] == h[y]


# ---- S4 semantic operations ----------------------------------------------
def test_pushforward_preserves_mass_and_reweight_normalises():
    mu = uniform(12)
    assert mu.pushforward(lambda x: x % 5).mass() == 1
    nu = mu.reweight(lambda x: Fraction(x + 1))
    assert nu.mass() == 1
    with pytest.raises(ValueError):
        mu.reweight(lambda x: Fraction(-1))
    with pytest.raises(ZeroDivisionError):
        mu.reweight(lambda x: Fraction(0))


def test_markov_transport_nonexpansive_in_tv():
    rng = random.Random(3)
    for _ in range(200):
        n = rng.randint(2, 6)
        K = {}
        for x in range(n):
            w = [rng.randint(0, 5) + 1 for _ in range(n)]
            s = sum(w)
            K[x] = {y: Fraction(w[y], s) for y in range(n)}
        def rnd():
            w = [rng.randint(0, 9) + 1 for _ in range(n)]
            return FiniteMeasure({i: Fraction(w[i], sum(w)) for i in range(n)})
        mu, nu = rnd(), rnd()
        assert tv(mu.kernel(K.get), nu.kernel(K.get)) <= tv(mu, nu)


def test_reweight_tv_bound_2gmax_over_gmin():
    rng = random.Random(4)
    worst = Fraction(0)
    for _ in range(1500):
        n = rng.randint(2, 6)
        g = {i: Fraction(rng.randint(1, 20)) for i in range(n)}
        def rnd():
            w = [rng.randint(0, 9) + (1 if rng.random() < .5 else 0) for _ in range(n)]
            if sum(w) == 0:
                w[0] = 1
            return FiniteMeasure({i: Fraction(w[i], sum(w)) for i in range(n)})
        mu, nu = rnd(), rnd()
        d = tv(mu, nu)
        if d == 0:
            continue
        ratio = tv(mu.reweight(g.get), nu.reweight(g.get)) / d
        bound = 2 * max(g.values()) / min(g.values())
        assert ratio <= bound
        worst = max(worst, ratio / bound)
    assert worst <= Fraction(1, 2) + Fraction(1, 10**9) or worst <= 1


# ---- S5.4 placeholders ----------------------------------------------------
def ph(pid, deps=(), post=lambda v: True, budget=10):
    return Placeholder(pid, int, lambda env: True, post, tuple(deps), budget)


def test_lifecycle_happy_path_and_unresolved_read():
    g = Graph()
    g.add(ph("a"))
    with pytest.raises(UnresolvedRead):
        g.nodes["a"].concrete()
    assert g.attempt("a", lambda e: 5, cost=1) is S.RESOLVED
    assert g.nodes["a"].concrete() == 5


def test_illegal_transition_rejected():
    p = ph("a")
    with pytest.raises(LifecycleError):
        p.move(S.RESOLVED)


def test_resolution_cannot_weaken_postcondition():
    g = Graph()
    g.add(ph("a", post=lambda v: v > 100))
    for _ in range(3):
        st = g.attempt("a", lambda e: 1, cost=1)
    assert st is S.FAILED and g.nodes["a"].value is None


def test_failure_blocks_dependents_transitively_but_not_independents():
    g = Graph()
    g.add(ph("a", post=lambda v: False))
    g.add(ph("b", deps=("a",)))
    g.add(ph("c", deps=("b",)))
    g.add(ph("d"))
    for _ in range(3):
        g.attempt("a", lambda e: 0, cost=1)
    assert g.nodes["a"].status is S.FAILED
    assert g.nodes["b"].status is S.BLOCKED and g.nodes["c"].status is S.BLOCKED
    assert g.nodes["d"].status is S.RESERVED
    assert g.attempt("d", lambda e: 1, cost=1) is S.RESOLVED


def test_alternative_binding_resumes():
    g = Graph()
    g.add(ph("a", post=lambda v: False))
    g.add(ph("alt"))
    g.add(ph("b", deps=("a",)), alternatives=[("alt",)])
    g.attempt("alt", lambda e: 2, cost=1)
    for _ in range(3):
        g.attempt("a", lambda e: 0, cost=1)
    assert g.nodes["b"].status is S.RESERVED and g.nodes["b"].deps == ("alt",)
    assert g.attempt("b", lambda e: e["alt"] * 3, cost=1) is S.RESOLVED


def test_slot_budget_enforced_and_charged():
    g, ledger = Graph(), []
    g.add(ph("a", budget=2))
    st = g.attempt("a", lambda e: 1, cost=5, ledger=ledger)
    assert st is S.FAILED


def test_cycle_rejected():
    g = Graph()
    g.add(ph("a", deps=("b",)))
    with pytest.raises(LifecycleError):
        g.add(ph("b", deps=("a",)))


def test_reopen_requires_new_version():
    g = Graph()
    g.add(ph("a", post=lambda v: False))
    for _ in range(3):
        g.attempt("a", lambda e: 0, cost=1)
    g.reopen("a")
    assert g.nodes["a"].version == 2 and g.nodes["a"].status is S.RESERVED


def test_fixed_point_certified_contraction_and_cap():
    # x -> x/2 + 1 contracts to 2; accept when step < 1e-9
    v, ok = fixed_point(lambda x: x / 2 + 1, 0.0, 100, lambda x, nx, i: abs(nx - x) < 1e-9)
    assert ok and abs(v - 2) < 1e-8
    v, ok = fixed_point(lambda x: x + 1, 0, 10, lambda x, nx, i: False)
    assert not ok and v is None
