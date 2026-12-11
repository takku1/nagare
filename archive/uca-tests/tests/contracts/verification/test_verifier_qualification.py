"""Layer V (rev10 Section 4, C4): the verifier is qualified like any other component."""
import random

from hypothesis import given, settings, strategies as st

from uca import synth as S

leaf = st.sampled_from(S.INPUTS)
expr = st.recursive(leaf, lambda ch: st.tuples(st.sampled_from(S.OPS), ch, ch), max_leaves=6)


def mutants(e):
    """Every single-node mutation: change one operator or one leaf."""
    if isinstance(e, str):
        for x in S.INPUTS:
            if x != e:
                yield x
        return
    op, l, r = e
    for o in S.OPS:
        if o != op:
            yield (o, l, r)
    for m in mutants(l):
        yield (op, m, r)
    for m in mutants(r):
        yield (op, l, m)


@settings(max_examples=60, deadline=None)
@given(expr)
def test_numeric_check_alone_rejects_meaning_changing_mutants(e):
    """The numeric half must catch mutants by itself, not lean on the identity check."""
    G = S.poly_of(e)
    for m in mutants(e):
        if S.poly_of(m) != G:
            assert not S.numeric_check(m, G, random.Random(1), bound=10**9)


@settings(max_examples=60, deadline=None)
@given(expr, st.integers(0, 10**6))
def test_correct_derivations_accepted_at_extreme_values(e, seed):
    G = S.poly_of(e)
    assert S.numeric_check(e, G, random.Random(seed), bound=10**12)


def test_powers_crossing_2_63_and_2_64():
    """Regression for R8b-INT: values in [2**63, 2**64) were coerced to float by numpy."""
    e = ("mul", ("mul", ("mul", "in1", "in1"), ("mul", "in1", "in1")), "in2")
    G = S.poly_of(e)
    for v in (62294, 2**16, 2**16 + 1, 3 * 10**5, 10**6):   # v**4 spans 2**63 .. 2**80
        env = {"in0": 1, "in1": -v, "in2": -613593, "in3": 1}
        gv = sum(c * (env["in1"] ** m[1]) * (env["in2"] ** m[2]) for m, c in G.items())
        assert S.evaluate(e, env) == gv
    assert all(S.verify(e, G, random.Random(t)) for t in range(200))


def test_verifier_does_not_depend_on_numpy(monkeypatch):
    monkeypatch.setattr(S, "np", None)
    e = ("mul", ("sub", "in1", "in3"), ("add", "in2", "in0"))
    assert S.verify(e, S.poly_of(e), random.Random(0), bound=10**12)


def test_verifier_shares_no_path_with_search(monkeypatch):
    """Independence: verification must not call the search."""
    def boom(*a, **k):
        raise AssertionError("verify called the search")
    monkeypatch.setattr(S, "Constructor", boom)
    monkeypatch.setattr(S, "forward_search", boom)
    e = ("add", "in0", ("mul", "in1", "in2"))
    assert S.verify(e, S.poly_of(e), random.Random(0))
