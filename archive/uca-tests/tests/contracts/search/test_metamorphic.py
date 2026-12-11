"""Layer C, Section 13 (metamorphic): coverage and costs are invariant under input renaming, operand
permutation and equivalent representations of the goal."""
import itertools
import random

from uca import bounds as Bd
from uca import reference as R
from uca import synth as S


def rename_dict(G, perm):
    return {tuple(m[perm[v]] for v in range(S.NV)): c for m, c in G.items()}


def test_search_coverage_invariant_under_input_renaming():
    rng = random.Random(5)
    perms = list(itertools.permutations(range(S.NV)))
    for topo, _, e in S.suite(13, 4):
        G = S.poly_of(e)
        d = S.n_ops(e) + 1
        x0, _ = S.Constructor("C", cap=20000).run(G, d)
        G2 = rename_dict(G, rng.choice(perms))
        x1, _ = S.Constructor("C", cap=20000).run(G2, d)
        assert (x0 is None) == (x1 is None), topo


def test_search_invariant_under_goal_representation():
    """The same polynomial built in a different term order is the same goal."""
    for _, _, e in S.suite(17, 3):
        G = S.poly_of(e)
        G_rev = dict(reversed(list(G.items())))
        d = S.n_ops(e) + 1
        assert S.Constructor("C", cap=5000).run(G, d) == S.Constructor("C", cap=5000).run(G_rev, d)


def test_optimum_invariant_under_operand_permutation():
    """V* of a + b equals V* of b + a, and of a * b and b * a."""
    ref = R.Reference(table_ops=3)
    rng = random.Random(6)
    pool = ref.levels[1] + ref.levels[2]
    for _ in range(200):
        a, b = rng.choice(pool), rng.choice(pool)
        for op in ("add", "mul"):
            assert ref.optimum(R.apply(op, a, b), 5)[0] == ref.optimum(R.apply(op, b, a), 5)[0]


def test_bounds_invariant_under_input_renaming():
    ref = R.Reference(table_ops=3)
    inputs = tuple(R.leaf(i) for i in range(R.NV))
    for p in ref.levels[3][:2000]:
        q = R._canon({tuple(m[v] for v in (3, 2, 1, 0)): c for m, c in p})
        assert Bd.tree(p, inputs) == Bd.tree(q, inputs)
        assert Bd.straight_line(p, inputs) == Bd.straight_line(q, inputs)
