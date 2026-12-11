"""Layer L (rev10 Sections 7 and 13): runner, acceptance and gate functions, tested before any preregistration uses them."""
import json

import pytest

from uca.lab import analysis as A
from uca.lab.runner import MemoryCeiling, code_hash, load, run


def units(n, calls):
    def mk(i):
        def thunk():
            calls.append(i)
            return {"i": i}
        return thunk
    return [(f"u/{i}", mk(i)) for i in range(n)]


def test_rows_written_and_resume_skips_done(tmp_path):
    out, calls = tmp_path / "rows.jsonl", []
    assert run(units(5, calls), out, mem_ceiling_mb=1e9) == 5
    assert run(units(7, calls), out, mem_ceiling_mb=1e9) == 2
    assert calls == [0, 1, 2, 3, 4, 5, 6]
    rows = load(out)
    assert len(rows) == 7 and all({"wall_s", "rss_mb", "rss_delta_mb"} <= r.keys() for r in rows)


def test_torn_last_line_is_redone(tmp_path):
    out, calls = tmp_path / "rows.jsonl", []
    run(units(2, calls), out, mem_ceiling_mb=1e9)
    with out.open("a") as f:
        f.write('{"key": "u/2", "i"')          # interrupted write
    run(units(3, calls), out, mem_ceiling_mb=1e9)
    assert calls[-1] == 2 and len(load(out)) == 3


def test_memory_ceiling_stops_cleanly_and_resumes(tmp_path):
    out, calls = tmp_path / "rows.jsonl", []
    with pytest.raises(MemoryCeiling):
        run(units(3, calls), out, mem_ceiling_mb=1)
    assert calls == [] and not load(out) if out.exists() else calls == []
    run(units(3, calls), out, mem_ceiling_mb=1e9)
    assert calls == [0, 1, 2]


def test_code_hash_tracks_content(tmp_path):
    p = tmp_path / "a.py"; p.write_text("x = 1")
    h1 = code_hash([p]); p.write_text("x = 2")
    assert code_hash([p]) != h1


def row(arm, topo, ok=True, checks=100, ops=3, gen_ops=3, exact=True, found=True, cap=False, wall=0.01, seed=1):
    return {"seed": seed, "arm": arm, "topo": topo, "found": found, "exact": exact, "ops": ops if found else None,
            "gen_ops": gen_ops, "checks": checks, "cap_hit": cap, "wall_s": wall} if ok else \
           {"seed": seed, "arm": arm, "topo": topo, "found": False, "exact": False, "ops": None,
            "gen_ops": gen_ops, "checks": checks, "cap_hit": cap, "wall_s": wall}


def test_acceptance_enforces_op_budget_and_exactness():
    assert A.accept_r8b(row("C", "shared"))
    assert not A.accept_r8b(row("C", "shared", ops=4, gen_ops=3))
    assert not A.accept_r8b(row("C", "shared", exact=False))
    assert not A.accept_r8b(row("C", "shared", ok=False))


def world(learned_checks=50, heur_checks=60, verify_fail=False, b_chain_cap=False):
    rows = []
    for t in ("chain", "balanced2", "balanced3", "irregular", "shared"):
        rows += [row("B", t, ok=(t == "chain"), checks=500, cap=(b_chain_cap and t == "chain"))]
        rows += [row("C", t, checks=100), row("D", t, checks=150), row("H", t, checks=140)]
        rows += [row("E", t, checks=learned_checks, exact=not (verify_fail and t == "shared")),
                 row("F", t, checks=150), row("Hc", t, checks=heur_checks)]
    return rows


def test_gates_pass_on_a_world_where_they_should():
    g = A.gates_r8b(world(), matched=True)
    assert all(v["pass"] for v in g.values()), g


def test_learn_gate_fails_when_learned_not_cheaper_than_math():
    assert not A.gates_r8b(world(learned_checks=90))["R8b-LEARN"]["pass"]


def test_matched_gate_fails_when_learned_ties_heuristic():
    g = A.gates_r8b(world(learned_checks=50, heur_checks=52), matched=True)
    assert g["R8b-LEARN"]["pass"] and not g["MATCHED"]["pass"]      # the R8b situation, reproduced


def test_int_gate_fails_on_one_verifier_failure():
    assert not A.gates_r8b(world(verify_fail=True))["R8b-INT"]["pass"]


def test_q_gate_fails_on_cap_hit():
    assert not A.gates_r8b(world(b_chain_cap=True))["R8b-Q"]["pass"]


def test_summary_separates_failure_kinds():
    s = A.summary([row("C", "x"), row("C", "x", ok=False, cap=True), row("C", "x", exact=False),
                   row("C", "x", ops=9, gen_ops=3)])
    assert (s["coverage"], s["cap_hits"], s["verify_failures"], s["over_budget"]) == (0.25, 1, 1, 1)
