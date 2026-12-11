"""Conformance probes: Z:\\wilderbeast against UCA rev4 contracts.

Run with wilderbeast's own interpreter (it carries z3/sympy):
    Z:\\wilderbeast\\.venv\\Scripts\\python.exe -m pytest conformance/test_wilderbeast.py
The external repository is only read and imported; every artifact goes to tmp_path.
"""
import json
import random
import sys
from pathlib import Path

import pytest

WB = Path(r"Z:\wilderbeast")
sys.path.insert(0, str(WB / "src"))
wilderbeast = pytest.importorskip("wilderbeast")
from wilderbeast.core.model import Budget, Exhausted, Ledger  # noqa: E402
from wilderbeast.core.store import Store  # noqa: E402
from wilderbeast.tools import logic  # noqa: E402
from wilderbeast.views import linear  # noqa: E402

MATRIX = json.loads((WB / "examples" / "linear-operator.json").read_text())


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "run")


# ---- S10 verifier is tri-state; unknown never authorises commitment -------
def test_verifier_valid_invalid_unknown(store):
    unsat = logic.solve(store, "(declare-const x Int)(assert (and (> x 0) (< x 0)))(check-sat)")
    sat = logic.solve(store, "(declare-const x Int)(assert (> x 0))(check-sat)")
    assert unsat["result"]["status"] == "unsat"    # equivalence query: no counterexample -> valid
    assert sat["result"]["status"] == "sat"        # counterexample exists -> invalid
    hard = ("(declare-const x Int)(declare-const y Int)(declare-const z Int)"
            "(assert (> x 1))(assert (> y 1))(assert (> z 1))"
            "(assert (= (+ (* x x x) (* y y y)) (* z z z)))(check-sat)")
    r = logic.solve(store, hard, timeout_ms=1)
    assert r["result"]["status"] in {"unknown", "error"}  # never silently "unsat"


def test_malformed_input_is_error_not_verdict(store):
    r = logic.solve(store, "(assert (frobnicate))(check-sat)")
    assert r["result"]["status"] in {"error", "unknown"}


# ---- S8/S15 representation conversion with verified equivalence -------------
def test_operator_lab_conversion_is_verified_and_cheaper(store):
    out = linear.discover(store, MATRIX)
    eq = [c for c in out["candidates"] if c["status"] == "equivalent_fixed_dimension"]
    assert len(eq) >= 1
    assert out["winner"]["metrics"]["arithmetic_operations"] < out["baseline_arithmetic_operations"]
    # Every accepted representation agrees with the dense operator on random integer inputs
    for c in eq:
        ns = {}
        src = store.get(c["source"])["payload"]["text"]
        exec(src, ns)  # emitted code from our own tmp store
        rng = random.Random(0)
        for _ in range(200):
            x = [rng.randint(-10**6, 10**6) for _ in range(len(MATRIX))]
            dense = [sum(a * b for a, b in zip(row, x)) for row in MATRIX]
            assert list(ns["apply"](x)) == dense


def test_tampered_representation_is_rejected(store):
    good = linear.propose(MATRIX)[0]["stages"]
    bad = [list(s) for s in good]
    bad[0][-1] += 1
    r = linear.validate(store, MATRIX, bad)
    assert r["result"]["status"] == "sat"  # counterexample => invalid, no commit


# ---- S2/S5 identity, versions, references validated -------------------------
def test_dangling_reference_rejected(store):
    with pytest.raises((ValueError, FileNotFoundError)):
        store.put("x", {"a": 1}, ("0" * 64,))


def test_tampered_artifact_detected(store):
    k = store.put("x", {"a": 1})
    p = store.path(k)
    p.write_bytes(p.read_bytes().replace(b'"a":1', b'"a":2'))
    with pytest.raises(ValueError):
        store.get(k)


def test_dependency_closure_verified(store):
    a = store.put("x", {"a": 1})
    b = store.put("y", {"b": 2}, (a,))
    c = store.put("z", {"c": 3}, (b,))
    assert store.verify(c) == 3


# ---- S10/S12 budget caps ----------------------------------------------------
def test_ledger_caps_raise():
    L = Ledger(Budget(max_states=2, max_solver_calls=1))
    L.charge_state(); L.charge_state()
    with pytest.raises(Exhausted):
        L.charge_state()
    L.charge_solver()
    with pytest.raises(Exhausted):
        L.charge_solver()


def test_wall_limit_is_cooperative_gap():
    """GAP vs rev4 S10 ('hard caps enforced by the runtime'): wilderbeast declares
    its in-process wall limit cooperative; native processes are timeout-bounded."""
    L = Ledger(Budget())
    assert "cooperative" in L.to_dict()["wall_limit"]


# ---- adversarial: try to make wilderbeast report something false ------------
def _dense_agrees(store, cand, M, trials=300):
    ns = {}
    exec(store.get(cand["source"])["payload"]["text"], ns)
    rng = random.Random(1)
    for _ in range(trials):
        x = [rng.randint(-10**9, 10**9) for _ in range(len(M))]
        if list(ns["apply"](x)) != [sum(a * b for a, b in zip(r, x)) for r in M]:
            return False
    return True


@pytest.mark.parametrize("M", [
    [[1, 0, 0], [3, 1, 0], [9, 3, 1]],                   # geometric: inverse is [1,-3]
    [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]],  # prefix sum
    [[1, 0, 0, 0], [3, 1, 0, 0], [6, 3, 1, 0], [10, 6, 3, 1]],  # triple prefix sum
])
def test_every_accepted_candidate_is_really_equivalent(store, M):
    out = linear.discover(store, M)
    for c in out["candidates"]:
        if c["status"] == "equivalent_fixed_dimension":
            assert _dense_agrees(store, c, M), c["method"]


@pytest.mark.parametrize("M", [
    [[1, 2], [3, 4]],                    # not lower-triangular Toeplitz
    [[1, 0], [0, 0]],                    # singular
    [[2, 0, 0], [1, 2, 0], [0, 1, 2]],   # inverse has non-integer coefficients
])
def test_no_false_winner_when_no_recurrence_exists(store, M):
    out = linear.discover(store, M)
    assert out["winner"] is None or _dense_agrees(store, out["winner"], M)


def test_claimed_cost_is_a_declared_model_not_a_measurement(store):
    """Critical note: 'arithmetic_operations' comes from a formula over the
    coefficients, not from counting executed operations or timing. Check the
    formula against an independent count of the emitted loop body."""
    out = linear.discover(store, MATRIX)
    for c in out["candidates"]:
        per = sum(sum(x != 0 for x in s[1:]) + sum(x not in (-1, 0, 1) for x in s[1:]) for s in c["stages"])
        assert c["metrics"]["arithmetic_operations"] == len(MATRIX) * per
