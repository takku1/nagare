"""Layer P (rev10 Section 13): randomized soundness of every decomposition step and of accepted derivations."""
import random

from hypothesis import given, settings, strategies as st

from uca import synth as S

leaf = st.sampled_from(S.INPUTS)
expr = st.recursive(leaf, lambda ch: st.tuples(st.sampled_from(S.OPS), ch, ch), max_leaves=6)
FAST = settings(max_examples=60, deadline=None)


def reconstruct(c):
    kind, op, pos, _, A, R = c
    if kind == "fact":
        return S.pmul(A, R)
    if op == "add":
        return S.padd(R, A)
    if op == "mul":
        return S.pmul(R, A)
    return S.padd(R, A, -1) if pos == 0 else S.padd(A, R, -1)


@FAST
@given(expr)
def test_every_candidate_reconstructs_its_goal(e):
    """psi(subgoal solutions) = goal, for inverse, division and factorization steps (Section 2.3)."""
    G = S.poly_of(e)
    for mode in ("C", "D"):
        for c in S.Constructor(mode).candidates(G):
            assert reconstruct(c) == G, (mode, c[:3])


@FAST
@given(expr, expr)
def test_division_is_exact_or_refused(a, b):
    A, B = S.poly_of(a), S.poly_of(b)
    G = S.pmul(A, B)
    q = S.divides(A, G)
    if A and G:          # dividing the zero polynomial may be refused; zero is reached as x - x
        assert q is not None and S.pmul(q, A) == G
    q2 = S.divides(A, S.padd(G, S.P_IN["in0"]))
    assert q2 is None or S.pmul(q2, A) == S.padd(G, S.P_IN["in0"])


@FAST
@given(expr)
def test_accepted_constructions_are_identities(e):
    G = S.poly_of(e)
    for mode, order in (("B", None), ("C", "heuristic"), ("D", None)):
        x, checks = S.Constructor(mode, order=order, cap=2000).run(G, S.n_ops(e) + 1)
        assert x is None or S.poly_of(x) == G
        assert checks <= 2001


@FAST
@given(expr)
def test_forward_enumeration_is_sound_and_minimal_size(e):
    G = S.poly_of(e)
    x, _ = S.forward_search(G, 3000)
    if x is not None:
        assert S.poly_of(x) == G and S.n_ops(x) <= S.n_ops(e)


@FAST
@given(expr, expr)
def test_verify_equals_exact_identity(a, b):
    assert S.verify(a, S.poly_of(b), random.Random(0)) == (S.poly_of(a) == S.poly_of(b))
