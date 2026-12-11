"""Layer L (rev11 Section 13): the S3 admission rule and the S20 failure cost, on synthetic rows with
known answers, and the runner's new per-task fields. Gate functions need these tests before any
preregistration uses them."""
import json

import pytest

from uca.lab import analysis as A
from uca.lab.runner import run


def row(task, found=True, ops=3, checks=10, gen_ops=3):
    return {"task": task, "found": found, "exact": found, "ops": ops if found else None,
            "gen_ops": gen_ops, "checks": checks, "cap_hit": not found, "wall_s": 0.0}


def test_task_cost_charges_failure_at_penalty():
    assert A.task_cost(row(0, checks=10, ops=3), penalty=100) == 13
    assert A.task_cost(row(0, found=False, checks=10), penalty=100) == 110
    assert A.task_cost(row(0, checks=10, ops=3), lam=0.5, penalty=100) == 8


def test_failing_fast_does_not_look_cheap():
    """S20: an arm that gives up after 1 check on half the tasks is not cheaper than one that
    solves everything with 20 checks, once failure costs the budget."""
    slow = [row(t, checks=20) for t in range(10)]
    quitter = [row(t, checks=1) if t % 2 else row(t, found=False, checks=1) for t in range(10)]
    naive_quitter = sum(r["checks"] for r in quitter) / 10
    assert naive_quitter < sum(r["checks"] for r in slow) / 10           # the trap
    assert A.J(quitter, penalty=200) > A.J(slow, penalty=200)             # avoided


def test_admit_accepts_a_cheaper_equal_component():
    h = [row(t, checks=100) for t in range(8)]
    k = [row(t, checks=50) for t in range(8)]
    v = A.admit(k, h, delta=0.1, penalty=1000)
    assert v["admit"] and v["coverage"] and v["cost"] and v["objective_ii"]


def test_admit_rejects_lower_coverage_even_if_cheaper():
    h = [row(t, checks=100) for t in range(8)]
    k = [row(t, checks=5) if t else row(t, found=False, checks=5) for t in range(8)]
    v = A.admit(k, h, delta=0.1, penalty=10)
    assert not v["coverage"] and not v["admit"]


def test_admit_rejects_worse_returned_cost():
    h = [row(t, checks=100, ops=3) for t in range(8)]
    k = [row(t, checks=50, ops=4, gen_ops=4) for t in range(8)]
    v = A.admit(k, h, delta=0.1, penalty=1000)
    assert v["cost"] and not v["objective_ii"] and not v["admit"]


def test_admit_credits_coverage_through_failure_cost():
    """A component that solves more tasks at higher check cost is admitted when the failure
    penalty makes the baseline's failures expensive."""
    h = [row(t, checks=10) if t < 6 else row(t, found=False, checks=10) for t in range(8)]
    k = [row(t, checks=40) for t in range(8)]
    v = A.admit(k, h, delta=0.05, penalty=500)
    assert v["coverage"] and v["cost"] and v["admit"]


def test_admit_requires_the_same_tasks():
    with pytest.raises(ValueError):
        A.admit([row(0)], [row(1)], delta=0.1, penalty=10)


def test_runner_records_cpu_and_optional_peak_allocation(tmp_path):
    out = tmp_path / "rows.jsonl"

    def alloc():
        x = [0] * 2_000_000
        return {"n": len(x)}
    run([("a", alloc)], out, mem_ceiling_mb=1e9, trace_alloc=True)
    run([("b", lambda: {"n": 0})], out, mem_ceiling_mb=1e9)
    rows = {json.loads(l)["key"]: json.loads(l) for l in out.read_text().splitlines()}
    assert rows["a"]["cpu_s"] >= 0 and rows["a"]["peak_alloc_mb"] > 10
    assert "cpu_s" in rows["b"] and "peak_alloc_mb" not in rows["b"]
