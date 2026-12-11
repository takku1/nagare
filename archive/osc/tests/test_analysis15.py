"""Fixtures for the rev15 analysis functions (rev15 §15: one fixture must fail each gate)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from osc import analysis15 as A  # noqa: E402
from osc.fabric15 import Fabric15  # noqa: E402


def test_wilson_known_values():
    lo, hi = A.wilson(9, 10)
    assert 0.59 < lo < 0.60 and 0.98 < hi < 0.99


def test_threshold_pass_and_fail():
    assert A.passes_threshold([1.0] * 9 + [0.995], 0.99)
    assert not A.passes_threshold([1.0] * 8 + [0.5, 0.98], 0.99)     # a failed seed cannot hide in the mean
    assert not A.passes_threshold([0.989] * 10, 0.99)


def test_h3e_three_outcomes():
    best = [0.80, 0.82, 0.79, 0.81, 0.80, 0.83, 0.78, 0.80, 0.81, 0.82]
    assert A.h3e_verdict([b + 0.10 for b in best], best, 0.05) == "advantage"
    assert A.h3e_verdict([b + 0.001 * ((-1) ** i) for i, b in enumerate(best)], best, 0.05) == "equivalence"
    noisy = [b + d for b, d in zip(best, [0.2, -0.2, 0.15, -0.1, 0.2, -0.2, 0.1, -0.15, 0.2, 0.0])]
    assert A.h3e_verdict(noisy, best, 0.05) == "inconclusive"


def test_replication_and_floor():
    assert A.replicates([0.99, 0.98, 1.0], 0.997)
    assert not A.replicates([0.90, 0.92, 0.91], 0.997)
    assert A.floor_claim([0.06, 0.05, 0.07, 0.06, 0.065], 0.0625, 0.02)
    assert not A.floor_claim([0.2, 0.25, 0.3, 0.22, 0.27], 0.0625, 0.02)


def test_neutral_init_passes_at_rev15_init_and_fails_at_old():
    torch.manual_seed(0)
    ok, rads = A.neutral_init(Fabric15(22, 8, 34, gate="state"), 22)
    assert ok, rads
    torch.manual_seed(0)
    bad, rads2 = A.neutral_init(Fabric15(22, 8, 34, gate="state", c_scale=1.5), 22)
    assert not bad, rads2


def test_flops_dense_coupling_share():
    assert 0.84 < A.coupling_share(34) < 0.86          # rev15 §15: about 85% at N = 34, G1
    assert A.coupling_share(128) > 0.95                 # the share grows with N


def test_noninferiority_one_sided():
    ref = [0.95, 0.96, 0.94, 0.95, 0.97, 0.95, 0.96, 0.94, 0.95, 0.96]
    assert A.noninferior([r - 0.005 for r in ref], ref, 0.03)[0]
    assert not A.noninferior([r - 0.08 for r in ref], ref, 0.03)[0]


def test_multistep_singular_values_at_init():
    torch.manual_seed(0)
    m = Fabric15(22, 8, 16, gate="state")
    x = torch.randint(0, 22, (12,))
    smax, smin = A.multistep_singular(m, x, start=1, h=10)
    assert 0 <= smin <= smax < 3.0          # no transient explosion at init; smin ~1e-3 (radial contraction) is expected


def test_capacity_score_matches_dev_values():
    gx = {(8, 2): .988, (8, 4): .870, (8, 6): .753, (8, 8): .568, (16, 2): 1.0, (16, 4): .984, (16, 6): .901, (16, 8): .769}
    assert abs(A.capacity_score(gx) - 0.854) < 0.001
    import pytest
    with pytest.raises(AssertionError):
        A.capacity_score({(8, 2): 1.0})


def test_swap_twin_generator_invariants():
    from osc import tasks14 as T14
    for P in (2, 4, 8):
        g = torch.Generator().manual_seed(P)
        x, y, x2, y2, _ = T14.binding_graded(500, P, g, twins=True)
        assert (y != y2).all()                                  # answers differ between twins
        assert (x[:, -1] == x2[:, -1]).all()                    # same queried key
        vals = x[:, 1:2 * P:2]
        assert all(len(set(r.tolist())) == P for r in vals)     # distinct values
        assert ((x != x2).sum(1) == 2).all()                    # exactly two value tokens exchanged
