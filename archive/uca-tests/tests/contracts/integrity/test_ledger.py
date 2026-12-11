"""Layer C, Section 2.2 (S2, S18, S19, S20): the ledger charges every event once, settles nodes of the
returned derivation at execution cost exactly once, and gives decisions charges that are lower
bounds however an event settles."""
import pytest
from hypothesis import given, settings, strategies as st

from uca.ledger import KINDS, Event, Ledger

nodes = st.sampled_from(["n0", "n1", "n2", "n3", "n4"])
events = st.builds(Event, kind=st.sampled_from(KINDS), node=st.one_of(st.none(), nodes),
                   c_search=st.floats(0, 5), c_exec=st.floats(0, 5))
x_exec = st.dictionaries(nodes, st.floats(0, 5), max_size=4)
lams = st.sampled_from([0.25, 1.0, 3.0])


@settings(max_examples=300, deadline=None)
@given(st.lists(events, max_size=25), x_exec, lams)
def test_conservation_and_single_charge(evs, x, lam):
    L = Ledger(lam=lam)
    for e in evs:
        L.charge(e)
    s = L.settle(x)
    assert s["events"] == len(evs)
    assert s["total"] == pytest.approx(s["exec"] + s["search"])
    # S19: every node of x is charged c_exec exactly once, so the execution part is the derivation's cost
    assert s["exec"] == pytest.approx(sum(x.values()))
    assert s["total"] >= sum(x.values()) - 1e-9


@settings(max_examples=300, deadline=None)
@given(st.lists(events, max_size=25), x_exec, lams)
def test_kappa_min_is_below_both_settlements(evs, x, lam):
    L = Ledger(lam=lam)
    for e in evs:
        assert L.kappa_min(e) <= L.charge(e) + 1e-12
        assert L.kappa_min(e) <= e.c_exec + 1e-12


def test_reuse_is_charged_once_and_a_repeat_is_real_work():
    L = Ledger(lam=1.0)
    L.charge(Event("materialize", "a", c_search=1, c_exec=1))
    L.charge(Event("materialize", "a", c_search=1, c_exec=1))   # computed again: an extra operation
    L.charge(Event("check", c_search=1))
    s = L.settle({"a": 1.0, "b": 2.0})
    assert s["exec"] == 3.0                          # a once (in search), b at execution
    assert s["search"] == 2.0                        # the repeat and the check
    assert s["charged_at_execution"] == ["b"]


def test_unit_costs_and_lambda_one_agree():
    L = Ledger(lam=1.0)
    for e in (Event("check"), Event("materialize", "a"), Event("candidate")):
        L.charge(e)
    assert L.settle({"a": 1.0})["total"] == L.provisional


def test_settled_total_differs_from_provisional_when_lambda_is_not_one():
    """S18: provisional charges use lam*c_search; settlement reclassifies materializations of x."""
    L = Ledger(lam=3.0)
    L.charge(Event("materialize", "a", c_search=1, c_exec=1))
    assert L.provisional == 3.0 and L.settle({"a": 1.0})["total"] == 1.0


def test_failure_costs_spent_ledger_plus_penalty():
    L = Ledger(lam=2.0)
    L.charge(Event("check", c_search=4))
    assert L.failed(penalty=100) == 108.0


def test_unknown_event_kind_is_refused():
    with pytest.raises(ValueError):
        Event("magic")
