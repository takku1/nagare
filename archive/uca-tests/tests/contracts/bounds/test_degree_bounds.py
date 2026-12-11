"""Layer B (rev11 Section 13; S5, S11, S20): every bound that may prune is admissible against exact
optima, exhaustively on enumerable domains.

Phase 11.1 exit criterion (Section 12): zero admissibility violations against the reference optima.
Each test that could only pass vacuously has a positive control showing the check can fail.
"""
import random

import pytest

from uca import bounds as Bd
from uca import reference as R

INPUTS = tuple(R.leaf(i) for i in range(R.NV))
ZERO = ()


@pytest.fixture(scope="module")
def ref4():
    return R.Reference(table_ops=4)


@pytest.fixture(scope="module")
def sl3():
    return R.straight_line_costs(3)


def all_polys(ref):
    for k, lv in enumerate(ref.levels):
        for p in lv:
            yield p, k


# ---- tree cost, initial state ------------------------------------------------------------------
def test_tree_bound_admissible_on_every_goal_to_4_ops(ref4):
    n = viol = 0
    for p, k in all_polys(ref4):
        n += 1
        viol += Bd.tree(p, INPUTS) > k
    assert n > 10_000 and viol == 0


def test_multiplication_bound_counts_only_multiplications(ref4):
    """The S13 sum is admissible because the multiplication bound bounds multiplications alone:
    every minimal witness has at least mul_tree multiplications and additive() additions."""
    def count(e, op):
        return 0 if isinstance(e, str) else (e[0] == op) + count(e[1], op) + count(e[2], op)
    for p, k in all_polys(ref4):
        w = ref4.wit[p]
        muls = count(w, "mul"); adds = k - muls
        assert muls >= Bd.mul_tree(p, INPUTS)
        assert adds >= Bd.additive(p, INPUTS)


def test_tree_bound_is_tight_somewhere(ref4):
    """Not vacuous: the bound equals V* on many goals, including powers and sums."""
    tight = sum(Bd.tree(p, INPUTS) == k for p, k in all_polys(ref4) if k > 0)
    assert tight > 100
    x = R.leaf(0)
    assert Bd.tree(R.mul(R.mul(x, x), x), INPUTS) == 2 == ref4.size[R.mul(R.mul(x, x), x)]


def test_zero_and_cancellation():
    """S20: the clamp and the zero goal. 0 = x - x costs 1; deg 0 = 0; the additive bound says 1."""
    x, y = R.leaf(0), R.leaf(1)
    assert R.add(x, x, -1) == ZERO
    assert Bd.mul_tree(ZERO, INPUTS) == 0 and Bd.tree(ZERO, INPUTS) == 1
    ref = R.Reference(table_ops=2)
    assert ref.size[ZERO] == 1
    # a cancelling goal: (x+y)(x-y) = x^2 - y^2, degree 2, not a monomial
    g = R.mul(R.add(x, y), R.add(x, y, -1))
    assert Bd.tree(g, INPUTS) == 2 <= ref.optimum(g, k_max=3)[0] == 3


def test_goal_in_state_costs_nothing():
    x = R.leaf(0)
    sq = R.mul(x, x)
    assert Bd.tree(sq, INPUTS + (sq,)) == 0 and Bd.straight_line(sq, INPUTS + (sq,)) == 0


def test_negative_coefficient_needs_an_additive_operation(ref4):
    x = R.leaf(0)
    neg = R.add(ZERO, x, -1)          # -x: a single term, coefficient -1
    assert not Bd.is_unit_monomial(neg)
    assert Bd.additive(neg, INPUTS) == 1 and ref4.size[neg] == 2   # (x - x) - x


# ---- intermediate states (S20) --------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(6))
def test_tree_bound_admissible_from_intermediate_states(ref4, seed):
    """M holds the inputs plus two intermediate values of degree up to 4, so m varies by state and the
    additive bound must switch itself off when a leaf is not a unit monomial."""
    rng = random.Random(seed)
    pool = ref4.levels[2] + ref4.levels[3]
    extra = tuple(rng.sample(pool, 2))
    ref = R.Reference(table_ops=3, extra=extra)
    M = INPUTS + extra
    n = viol = 0
    for p, k in all_polys(ref):
        n += 1
        viol += Bd.tree(p, M) > k
    assert n > 1000 and viol == 0


def test_additive_bound_would_be_unsound_with_non_monomial_leaves():
    """Positive control for the guard in additive(): with x+y available, x+y costs 0 and
    (x+y)*x costs 1 with no addition, so claiming an addition is needed would be wrong."""
    x, y = R.leaf(0), R.leaf(1)
    s = R.add(x, y)
    g = R.mul(s, x)
    ref = R.Reference(table_ops=1, extra=(s,))
    assert ref.size[g] == 1
    assert Bd.additive(g, INPUTS + (s,)) == 0              # guarded
    assert not Bd.is_unit_monomial(g)                      # an unguarded rule would have said 1 + mul


# ---- straight-line cost -------------------------------------------------------------------------
def test_straight_line_bound_admissible_to_3_ops(sl3):
    viol = sum(Bd.straight_line(p, INPUTS) > c for p, c in sl3.items())
    assert len(sl3) > 4000 and viol == 0


def test_straight_line_never_exceeds_tree_cost(sl3, ref4):
    """Sharing never costs more. Goals missing from the 4-op tree table have tree cost >= 5 > 3."""
    shared = 0
    for p, c in sl3.items():
        assert c <= ref4.size.get(p, 5)
        shared += p not in ref4.size
    assert shared > 0      # sharing reaches goals that trees of the same size cannot


@pytest.mark.slow
def test_straight_line_bound_admissible_to_4_ops():
    sl = R.straight_line_costs(4)
    assert sum(Bd.straight_line(p, INPUTS) > c for p, c in sl.items()) == 0


def test_straight_line_bound_applied_to_tree_cost_is_weak_not_wrong(ref4):
    """The rev10 confusion (A2): log2 is a straight-line bound. Under tree cost x^16 needs 15;
    the straight-line bound gives 4, admissible but loose."""
    x = R.leaf(0)
    p = x
    for _ in range(15):
        p = R.mul(p, x)
    assert Bd.mul_sl(p, INPUTS) == 4 and Bd.mul_tree(p, INPUTS) == 15


# ---- degree gain K (S11) ------------------------------------------------------------------------
def _cube_trees(n):
    """Trees with ops add, sub, mul and a library procedure cub(a, b) = a*a*b (cost 1), whose output
    degree 2da + db <= 2(da + db): declared gain K = 2."""
    if n == 0:
        yield from range(R.NV)
        return
    for i in range(n):
        for l in _cube_trees(i):
            for r in _cube_trees(n - 1 - i):
                for op in ("add", "sub", "mul", "cub"):
                    yield (op, l, r)


def _cpoly(t):
    if isinstance(t, int):
        return R.leaf(t)
    a, b = _cpoly(t[1]), _cpoly(t[2])
    return R.mul(R.mul(a, a), b) if t[0] == "cub" else R.apply(t[0], a, b)


@pytest.fixture(scope="module")
def cube_costs():
    best = {}
    for n in range(3):
        for t in _cube_trees(n):
            best.setdefault(_cpoly(t), n)
    return best


def test_gain_bound_admissible_with_a_gain_2_procedure(cube_costs):
    assert all(Bd.tree(p, INPUTS, K=2) <= c for p, c in cube_costs.items())
    assert all(Bd.straight_line(p, INPUTS, K=2) <= c for p, c in cube_costs.items())


def test_base_bound_is_unsound_once_the_procedure_is_loaded(cube_costs):
    """Positive control for S5/S11: keeping K = 1 after loading cub prunes goals it can build."""
    viol = [p for p, c in cube_costs.items() if Bd.tree(p, INPUTS, K=1) > c]
    assert viol, "the K = 1 bound should be violated by cub(x, x) = x^3 at cost 1"


def test_unverified_procedure_disables_degree_pruning():
    x = R.leaf(0)
    p = R.mul(R.mul(R.mul(x, x), x), x)
    assert Bd.ops_gain(p, INPUTS, Bd.INF) == 0
    assert Bd.tree(p, INPUTS, K=Bd.INF) == Bd.additive(p, INPUTS) == 0


def test_gain_bound_is_monotone_in_K(ref4):
    rng = random.Random(4)
    for p in rng.sample(ref4.levels[4], 500):
        vals = [Bd.ops_gain(p, INPUTS, K) for K in (1, 1.5, 2, 4, Bd.INF)]
        assert vals == sorted(vals, reverse=True)


# ---- depth bound used by the search (synth.Constructor bound=True) -------------------------------
def _depth_table(base, t_max):
    seen = {p: 0 for p in base}
    layer = list(base)
    for t in range(1, t_max + 1):
        cur = list(seen)
        new = []
        for a in cur:
            for b in cur:
                for op in R.OPS:
                    r = R.apply(op, a, b)
                    if r not in seen:
                        seen[r] = t
                        new.append(r)
        layer = new
    return seen


def test_depth_bound_admissible_with_input_leaves():
    tab = _depth_table(INPUTS, 2)
    assert all(Bd.depth(Bd.deg(p), 1) <= t for p, t in tab.items())


def test_depth_bound_admissible_with_synth_leaves():
    """synth's leaves are inputs and one-op primitives (degree <= 2)."""
    prim = list(_depth_table(INPUTS, 1))
    tab = _depth_table(prim, 1)
    assert all(Bd.depth(Bd.deg(p), 2) <= t for p, t in tab.items())
    assert any(Bd.depth(Bd.deg(p), 2) == 1 for p, t in tab.items() if t == 1)   # tight somewhere
