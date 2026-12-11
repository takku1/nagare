"""Layer B: the bound wired into the search prunes only what cannot succeed.

With bound=True, synth.Constructor prunes a goal when its degree needs more tree depth than remains.
Soundness consequence: whenever the unbounded search returns a construction, the bounded search
returns the same one (pruned branches could not have produced a result) with no more checks.
"""
import pytest

from uca import synth as S


@pytest.mark.parametrize("mode", ["B", "C"])
def test_bounded_search_returns_the_same_construction(mode):
    pruned_any = False
    for topo, _, e in S.suite(11, 6):
        G = S.poly_of(e)
        d = S.n_ops(e) + 1
        u = S.Constructor(mode, cap=4000)
        b = S.Constructor(mode, cap=4000, bound=True)
        xu, cu = u.run(G, d)
        xb, cb = b.run(G, d)
        if xu is not None:
            assert xb == xu, topo
            assert cb <= cu
        pruned_any |= b.pruned > 0
        assert b.bound_evals >= b.pruned
    assert pruned_any, "positive control: the bound should prune on this suite"


def test_bound_is_off_by_default():
    c = S.Constructor("C", cap=500)
    c.run(S.poly_of(S.suite(3, 1)[0][2]), 3)
    assert c.bound_evals == 0 and c.pruned == 0
