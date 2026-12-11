import numpy as np
import pytest

from ldgn.v5 import (completion_mask, counterfactual_advantages, geodesic_phase,
                     hard_select, legal_complete_instructions, normalise_advantages,
                     PrimitiveProgram, promote_option, program_manifest, scalar_retain)


def test_typed_update_contracts():
    assert scalar_retain(0.2, 0.8, 0.25) == pytest.approx(0.35)
    with pytest.raises(ValueError):
        scalar_retain(0.2, 0.8, 1.1)
    assert hard_select(True, "new", "old") == "new"
    assert hard_select(False, "new", "old") == "old"


def test_geodesic_preserves_unit_norm_and_antipodes():
    s = np.array([1.0, 0.0])
    v = np.array([-1.0, 0.0])
    out = geodesic_phase(s, v, 0.5)
    assert np.linalg.norm(out) == pytest.approx(1.0, abs=1e-8)
    # deterministic +pi decision at the antipode
    assert np.allclose(out, [0.0, 1.0], atol=1e-8)
    with pytest.raises(ValueError):
        geodesic_phase(np.array([2.0, 0.0]), v, 0.5)


def test_completion_masks_are_real_masks():
    # Only two candidates can ever complete the compare pair.
    assert completion_mask("COMPARE", "rhs", {"lhs": "A"}) == ["B"]
    assert completion_mask("COMPARE", "lhs", {"rhs": "A"}) == ["B"]
    instructions = legal_complete_instructions()
    assert instructions["STOP"] == [{}]
    assert all(a["lhs"] != a["rhs"] for a in instructions["COMPARE"])


def test_counterfactual_credit_and_normalisation():
    rewards = np.array([1.0, 0.0, 1.0])
    costs = np.array([0.0, 0.0, 10.0])
    adv = counterfactual_advantages(rewards, costs, costs_included=False)
    assert adv.sum() == pytest.approx(0.0, abs=1e-12)
    adv_cost = counterfactual_advantages(rewards, costs, costs_included=True)
    assert adv_cost[-1] < adv_cost[0]  # equal reward, higher cost => lower Q
    z = normalise_advantages(adv_cost)
    assert z.std() == pytest.approx(1.0, abs=1e-12)


def test_program_promotion_requires_semantics_and_value():
    good = PrimitiveProgram("BIND-READ", True, False, expected_uses=10,
                            discovery_cost=1.0, maintenance_cost=0.5,
                            primitive_cost=100.0, compiled_cost=10.0)
    assert promote_option(good)
    assert good.break_even_uses() == 1
    assert program_manifest(good)["hash"]

    changed = PrimitiveProgram("BAD", True, True, expected_uses=100,
                               primitive_cost=100.0, compiled_cost=1.0)
    assert not promote_option(changed)
