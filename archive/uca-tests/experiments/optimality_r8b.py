"""Rev10 phase 10.2, descriptive analysis (no gates, nothing preregistered): the true optimum V* of
every R8b task, joined to the replay rows (results/r8b_rows.jsonl).

Questions:
1. How often is the generator's op count (the R8b op budget) above the true optimum?
2. Per arm, how far are returned derivations from optimal (objective (ii), amendment A4)?

Writes results/r8b_optimum_rows.jsonl (one row per seed/task, resumable) and results/r8b_optimality.json.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uca import reference as R  # noqa: E402
from uca import synth as S  # noqa: E402
from uca.lab.runner import MemoryCeiling, code_hash, load, run  # noqa: E402

PRE = json.loads((ROOT / "experiments" / "preregistration_r8b.json").read_text())
OUT = ROOT / "results" / "r8b_optimum_rows.jsonl"
SUMMARY = ROOT / "results" / "r8b_optimality.json"
REPLAY = ROOT / "results" / "r8b_rows.jsonl"
HELD = {"balanced3", "irregular", "shared"}


def units(ref, seed):
    n = PRE["benchmark"]["tasks_per_topology_per_seed"]
    for i, (topo, _, e) in enumerate(S.suite(seed, n)):
        def thunk(seed=seed, i=i, topo=topo, e=e):
            g = R.from_synth(S.poly_of(e))
            v, w = ref.optimum(g, k_max=S.n_ops(e))
            assert v is not None and R.poly(w) == g  # the generated tree itself is a witness
            return {"seed": seed, "i": i, "topo": topo, "gen_ops": S.n_ops(e), "opt": v}
        yield f"{seed}/{i}", thunk


def analyse():
    opt = {(r["seed"], r["i"]): r for r in load(OUT)}
    gen_gap = defaultdict(lambda: [0, 0])
    for r in opt.values():
        gen_gap[r["topo"]][0] += 1
        gen_gap[r["topo"]][1] += r["opt"] < r["gen_ops"]
    arms = defaultdict(lambda: {"n": 0, "solved": 0, "optimal": 0, "excess": 0, "within_gen": 0,
                                "acc_gen_budget": 0, "acc_opt_budget": 0})
    for row in load(REPLAY):
        if row["topo"] not in HELD:
            continue
        seed, arm, i = row["key"].split("/")
        o = opt[(int(seed), int(i))]
        a = arms[(int(seed), arm)]
        a["n"] += 1
        if row["found"] and row["exact"]:
            a["solved"] += 1
            a["optimal"] += row["ops"] == o["opt"]
            a["excess"] += row["ops"] - o["opt"]
            a["acc_gen_budget"] += row["ops"] <= o["gen_ops"]
            a["acc_opt_budget"] += row["ops"] <= o["opt"]
    out = {"generator_above_optimum": {t: {"n": n, "frac": k / n} for t, (n, k) in sorted(gen_gap.items())},
           "arms_heldout": {}}
    for (seed, arm), a in sorted(arms.items()):
        s = a["solved"] or 1
        out["arms_heldout"].setdefault(arm, {})[seed] = {
            "coverage_exact": a["solved"] / a["n"],
            "coverage_gen_budget": a["acc_gen_budget"] / a["n"],
            "coverage_optimal": a["acc_opt_budget"] / a["n"],
            "optimal_frac_of_solved": a["optimal"] / s,
            "mean_excess_ops": a["excess"] / s}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem-mb", type=float, default=6000)
    a = ap.parse_args()
    ref = R.Reference(table_ops=5)
    print("table built", len(ref.size), flush=True)
    try:
        for s in PRE["benchmark"]["fresh_seeds"]:
            run(units(ref, s), OUT, mem_ceiling_mb=a.mem_mb)
            print("seed", s, "done", flush=True)
    except MemoryCeiling as ex:
        print("memory ceiling:", ex, "- rerun to resume", flush=True)
        sys.exit(3)
    res = analyse()
    res["meta"] = {"code_hash": code_hash([ROOT / "uca" / "reference.py", ROOT / "uca" / "synth.py", Path(__file__)]),
                   "table_ops": 5, "descriptive": True}
    SUMMARY.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["generator_above_optimum"]))
