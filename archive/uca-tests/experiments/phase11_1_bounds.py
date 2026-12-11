"""Phase 11.1 (rev11 Section 12): structural lower bounds.

Exit criterion, fixed in the spec before any run: zero layer-B admissibility violations against the
reference optima. This script runs layer B and records its outcome first; nothing below can change it.

Then a descriptive comparison, with no gates: the R8b search arms with and without the depth bound
(uca.bounds.depth wired into synth.Constructor, bound=True), on the R8b fresh seeds and tasks, with
the same check cap. Per task: coverage, exactness, returned ops, generator ops, the true optimum V*
(from results/r8b_optimum_rows.jsonl), checks, bound evaluations, prunes, CPU and wall time, and
optionally peak allocation (--trace-alloc; traced timings are not comparable with untraced ones).

  py experiments/phase11_1_bounds.py [--limit N] [--trace-alloc] [--mem-mb 6000]

Rows: results/p11_1_rows.jsonl (resumable). Summary: results/p11_1_summary.json.
"""
import argparse
import json
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uca import synth as S  # noqa: E402
from uca.lab.runner import MemoryCeiling, code_hash, load, run  # noqa: E402

PRE = json.loads((ROOT / "experiments" / "preregistration_r8b.json").read_text())
CAP = PRE["benchmark"]["check_cap_per_task"]
OUT = ROOT / "results" / "p11_1_rows.jsonl"
SUMMARY = ROOT / "results" / "p11_1_summary.json"
OPT = ROOT / "results" / "r8b_optimum_rows.jsonl"
ARMS = {"B": ("B", False), "B+bound": ("B", True), "C": ("C", False), "C+bound": ("C", True)}


def layer_b():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=",
                        str(ROOT / "tests" / "contracts" / "bounds")], capture_output=True, text=True, cwd=ROOT)
    last = (r.stdout.strip().splitlines() or [""])[-1]
    return {"exit_code": r.returncode, "result": last, "pass": r.returncode == 0}


def units(seed, limit):
    opt = {(r["seed"], r["i"]): r["opt"] for r in load(OPT)} if OPT.exists() else {}
    suite = S.suite(seed, PRE["benchmark"]["tasks_per_topology_per_seed"])
    if limit:
        suite = suite[:limit]
    for arm, (mode, bound) in ARMS.items():
        for i, (topo, _, e) in enumerate(suite):
            def thunk(arm=arm, mode=mode, bound=bound, topo=topo, e=e, i=i):
                G = S.poly_of(e)
                c = S.Constructor(mode, cap=CAP, bound=bound)
                x, checks = c.run(G, S.n_ops(e) + 1)
                exact = x is not None and S.verify(x, G, random.Random(seed * 100003 + i))
                return {"seed": seed, "i": i, "task": f"{seed}/{i}", "arm": arm, "topo": topo,
                        "found": x is not None, "exact": exact, "ops": S.n_ops(x) if x is not None else None,
                        "gen_ops": S.n_ops(e), "opt": opt.get((seed, i)), "checks": checks,
                        "cap_hit": x is None and checks >= CAP, "bound_evals": c.bound_evals, "pruned": c.pruned}
            yield f"{seed}/{arm}/{i}", thunk


def summarize(rows):
    out = defaultdict(dict)
    by = defaultdict(list)
    for r in rows:
        by[(r["arm"], r["topo"])].append(r)
        by[(r["arm"], "all")].append(r)
    for (arm, topo), rs in sorted(by.items()):
        solved = [r for r in rs if r["found"] and r["exact"]]
        out[arm][topo] = {
            "n": len(rs), "coverage": len(solved) / len(rs),
            "verify_failures": sum(r["found"] and not r["exact"] for r in rs),
            "mean_checks": mean(r["checks"] for r in rs), "mean_cpu_ms": 1000 * mean(r["cpu_s"] for r in rs),
            "mean_wall_ms": 1000 * mean(r["wall_s"] for r in rs),
            "mean_bound_evals": mean(r["bound_evals"] for r in rs), "mean_pruned": mean(r["pruned"] for r in rs),
            "optimal_of_solved": (sum(r["opt"] is not None and r["ops"] == r["opt"] for r in solved) / len(solved))
            if solved else None,
            "peak_alloc_mb_max": max((r.get("peak_alloc_mb") or 0) for r in rs) or None}
    return out


def paired(rows):
    """Same task, with and without the bound: does the bound change the result, and by how much work."""
    idx = {(r["task"], r["arm"]): r for r in rows}
    res = {}
    for base in ("B", "C"):
        pairs = [(idx[(t, base)], idx[(t, base + "+bound")]) for (t, a) in idx if a == base and (t, base + "+bound") in idx]
        if not pairs:
            continue
        res[base] = {"tasks": len(pairs),
                     "same_result": sum(u["found"] == b["found"] and u["ops"] == b["ops"] for u, b in pairs),
                     "bound_solves_extra": sum(b["found"] and not u["found"] for u, b in pairs),
                     "bound_loses": sum(u["found"] and not b["found"] for u, b in pairs),
                     "checks_ratio": sum(b["checks"] for _, b in pairs) / max(1, sum(u["checks"] for u, _ in pairs)),
                     # CPU timers on Windows tick at ~15.6 ms, so report totals, not a ratio of tiny sums
                     "cpu_s_total": {"unbounded": sum(u["cpu_s"] for u, _ in pairs),
                                     "bounded": sum(b["cpu_s"] for _, b in pairs)},
                     "wall_s_total": {"unbounded": sum(u["wall_s"] for u, _ in pairs),
                                      "bounded": sum(b["wall_s"] for _, b in pairs)}}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="tasks per seed (0 = all); a smoke run")
    ap.add_argument("--trace-alloc", action="store_true")
    ap.add_argument("--mem-mb", type=float, default=6000)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    exit_criterion = layer_b()
    print("layer B:", exit_criterion["result"], flush=True)
    try:
        for s in PRE["benchmark"]["fresh_seeds"]:
            run(units(s, a.limit), a.out, mem_ceiling_mb=a.mem_mb, trace_alloc=a.trace_alloc)
            print("seed", s, "done", flush=True)
    except MemoryCeiling as m:
        print("stopped cleanly:", m, "- rerun to resume", flush=True)
        sys.exit(3)
    rows = load(a.out)
    meta = {"code_hash": code_hash([ROOT / "uca" / "synth.py", ROOT / "uca" / "bounds.py", Path(__file__)]),
            "limit": a.limit, "trace_alloc": a.trace_alloc, "cap": CAP, "descriptive": True}
    summary = {"meta": meta, "exit_criterion_layer_B": exit_criterion, "paired": paired(rows), "by_arm": summarize(rows)}
    out = SUMMARY if a.out == OUT else a.out.with_suffix(".summary.json")
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({"exit": exit_criterion["pass"], "paired": summary["paired"]}, indent=1))
