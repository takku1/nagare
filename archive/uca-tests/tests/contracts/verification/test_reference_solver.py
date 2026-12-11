"""Rev10 phase 10.2 / amendment A7: the exhaustive reference solver is qualified before its optima count.

Differential: against synth's independent enumeration and against sympy.
Exhaustive optimality: against brute-force enumeration of every tree, with no dedup.
Split query: the beyond-table query must reproduce the table where both apply.
Metamorphic: V* is invariant under renaming inputs.
"""
import itertools
import random

import pytest
import sympy as sp
from hypothesis import given, settings, strategies as st

from uca import reference as R
from uca import synth as S

SYMS = sp.symbols("in0 in1 in2 in3")


@pytest.fixture(scope="module")
def ref4():
    return R.Reference(table_ops=4)


@pytest.fixture(scope="module")
def ref2():
    return R.Reference(table_ops=2)


def to_sym(p):
    return sp.expand(sum(c * sp.Mul(*[s ** k for s, k in zip(SYMS, m)]) for m, c in p))


def expr_sym(e):
    if isinstance(e, str):
        return SYMS[R.NAMES.index(e)]
    a, b = expr_sym(e[1]), expr_sym(e[2])
    return a + b if e[0] == "add" else a - b if e[0] == "sub" else a * b


# ---- differential ------------------------------------------------------------------------------
def test_levels_match_synth_enumeration(ref4):
    L = S.forward_levels(4)
    for k in range(5):
        mine = set(ref4.levels[k])
        theirs = {R.from_synth(dict(kk)) for kk in L[k]}
        assert mine == theirs, k


def test_witnesses_are_exact_and_minimal_cost(ref4):
    rng = random.Random(0)
    entries = [p for k in range(4) for p in ref4.levels[k]] + rng.sample(ref4.levels[4], 2000)
    for p in entries:
        w = ref4.wit[p]
        assert R.cost(w) == ref4.size[p]
        assert R.poly(w) == p
    for p in rng.sample(entries, 300):  # sympy is slow; a sample suffices for the second implementation
        assert sp.expand(expr_sym(ref4.wit[p]) - to_sym(p)) == 0


@settings(max_examples=200, deadline=None)
@given(st.lists(st.tuples(st.tuples(*[st.integers(0, 2)] * 4), st.integers(-3, 3)), max_size=4),
       st.lists(st.tuples(st.tuples(*[st.integers(0, 2)] * 4), st.integers(-3, 3)), min_size=1, max_size=3))
def test_exact_division_round_trip(a, b):
    p, q = R._canon(dict(a)), R._canon(dict(b))
    if not q:
        return
    g = R.mul(p, q)
    assert R.exact_div(g, q) == p
    # sympy agrees on divisibility of g + a monomial not in g
    h = R.add(g, (((3, 0, 0, 1), 1),))
    d = R.exact_div(h, q)
    if d is not None:
        assert R.mul(d, q) == h


def test_exact_division_refuses_non_divisors():
    x, y = R.leaf(0), R.leaf(1)
    assert R.exact_div(R.add(R.mul(x, x), y), x) is None
    assert R.exact_div(x, ()) is None
    assert R.exact_div(R.mul(x, y), R.add(x, x)) is None  # 2x does not divide xy over Z


# ---- exhaustive optimality without dedup ---------------------------------------------------------
def all_trees(n):
    if n == 0:
        yield from R.NAMES
        return
    for i in range(n):
        for l in all_trees(i):
            for r in all_trees(n - 1 - i):
                for op in R.OPS:
                    yield (op, l, r)


def test_dedup_enumeration_is_optimal_against_brute_force(ref2):
    best = {}
    for n in range(4):  # 3 ops: every tree, no dedup (~38k trees)
        for t in all_trees(n):
            p = R.poly(t)
            best[p] = min(best.get(p, n), n)
    for p, n in best.items():
        if n <= 2:
            assert ref2.size[p] == n
        else:
            assert ref2.optimum(p, k_max=3)[0] == n
    assert set(best) >= set(ref2.size)


# ---- the split query reproduces the table ------------------------------------------------------------
def test_split_query_matches_table(ref4, ref2):
    rng = random.Random(1)
    for k in (3, 4):
        sample = ref4.levels[k] if k == 3 else rng.sample(ref4.levels[k], 600)
        for p in sample:
            v, w = ref2.optimum(p, k_max=4)
            assert v == k, (k, p)
            assert R.poly(w) == p and R.cost(w) == k


def test_split_query_returns_none_beyond_k_max(ref2):
    x = R.leaf(0)
    p = x
    for _ in range(4):
        p = R.mul(p, x)  # x^5: under tree cost (no sharing) it needs deg - 1 = 4 multiplications
    assert ref2.optimum(p, k_max=3) == (None, None)
    assert ref2.optimum(p, k_max=4)[0] == 4


# ---- metamorphic -----------------------------------------------------------------------------------
def rename(p, perm):
    return R._canon({tuple(m[perm[v]] for v in range(4)): c for m, c in p})


def test_optimum_invariant_under_input_renaming(ref4):
    rng = random.Random(2)
    perms = list(itertools.permutations(range(4)))
    for p in rng.sample(ref4.levels[3] + ref4.levels[4], 1500):
        perm = rng.choice(perms)
        assert ref4.size[rename(p, perm)] == ref4.size[p]


def test_r8b_generator_costs_bound_optimum(ref4):
    """V* <= the generator's op count on generated goals (generated tree is itself a witness)."""
    for topo, _, e in S.suite(7, 20):
        if S.n_ops(e) > 5:
            continue
        g = R.from_synth(S.poly_of(e))
        v, w = ref4.optimum(g, k_max=5)
        assert v is not None and v <= S.n_ops(e)
        assert R.poly(w) == g
