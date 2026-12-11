"""Layer B, S13: composed bounds are admissible, and the composition rule refuses what is unsound.

max of admissible bounds is always admissible; a sum is admissible only over disjoint ledger events.
"""
import pytest

from uca import bounds as Bd
from uca import reference as R

INPUTS = tuple(R.leaf(i) for i in range(R.NV))


@pytest.fixture(scope="module")
def ref4():
    return R.Reference(table_ops=4)


def test_max_of_all_bounds_is_admissible(ref4):
    for k, lv in enumerate(ref4.levels):
        for p in lv:
            b = Bd.compose_max(Bd.tree(p, INPUTS), Bd.straight_line(p, INPUTS),
                               Bd.ops_gain(p, INPUTS, 2), Bd.additive(p, INPUTS))
            assert b <= k


def test_disjoint_sum_is_admissible(ref4):
    for k, lv in enumerate(ref4.levels):
        for p in lv:
            assert Bd.compose_sum((Bd.mul_tree(p, INPUTS), "mul"), (Bd.additive(p, INPUTS), "add")) <= k


def test_overlapping_sum_is_refused():
    with pytest.raises(ValueError):
        Bd.compose_sum((3, "mul"), (2, "mul"))


def test_overlapping_sum_would_be_unsound(ref4):
    """Positive control: two bounds on multiplications, summed, exceed V* (x^5: 4 + 3 > 4)."""
    x = R.leaf(0)
    p = x
    for _ in range(4):
        p = R.mul(p, x)
    v = R.Reference(table_ops=2).optimum(p, k_max=4)[0]
    assert v == 4
    assert Bd.mul_tree(p, INPUTS) + Bd.mul_sl(p, INPUTS) > v


def test_dominance_pruning_sum_uses_disjoint_parts():
    """Section 2.4: c_lower(a|s) + L_lower(a|s) sums the search events of a and the cost-to-go after a.
    The names make the disjointness explicit, so the composition is accepted."""
    assert Bd.compose_sum((2.0, "search_events_of_a"), (5.0, "cost_to_go_after_a")) == 7.0
