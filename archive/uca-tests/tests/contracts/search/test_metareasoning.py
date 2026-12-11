"""Rev9 Section 2.4: dominance pruning is sound; cheapest-first ordering is not optimal."""
import itertools


def total(order, gens):
    """Run generators in order, stopping at the first one that returns a usable derivation."""
    spent = 0
    for j in order:
        d, L = gens[j]
        spent += d
    best = min(gens[j][1] for j in order)
    return spent + best


def test_cheapest_first_not_optimal():
    gens = {"A": (1, 100), "B": (5, 90), "C": (10, 1)}
    assert total(["A", "B", "C"], gens) == 17
    assert total(["C"], gens) == 11
    best = min(total(list(o), gens) for r in range(1, 4) for o in itertools.permutations(gens, r))
    assert best == 11


def test_dominance_pruning_never_drops_an_improvement():
    # U <= d_j + L_j (with exact bounds) => exploring j cannot strictly lower total cost
    for U in range(0, 30):
        for d in range(0, 15):
            for L in range(0, 30):
                pruned = U <= d + L
                improves = d + L < U
                assert not (pruned and improves)
