"""R8b confirmatory run (preregistration_r8b.json). Run once."""
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uca import synth as S  # noqa: E402

PRE = json.loads((ROOT / "experiments" / "preregistration_r8b.json").read_text())
CAP = PRE["benchmark"]["check_cap_per_task"]
HELD = {"balanced3", "irregular", "shared"}
TRAIN_TOPO = {"chain", "balanced2"}


def arm_run(name, ctor, suite, rv):
    rows = []
    for topo, _, e in suite:
        G = S.poly_of(e); dep = S.n_ops(e) + 1
        t = time.perf_counter()
        if name == "A":
            x, c = S.forward_search(G, CAP)
        else:
            x, c = ctor().run(G, dep)
        dt = time.perf_counter() - t
        rows.append({"topo": topo, "found": x is not None, "ok": S.verify(x, G, rv) if x is not None else False,
                     "checks": c, "s": dt, "ops": S.n_ops(x) if x is not None else None, "gen_ops": S.n_ops(e)})
    return rows


def summarize(rows, topos=None):
    rs = [r for r in rows if topos is None or r["topo"] in topos]
    n = len(rs)
    return {"n": n, "coverage": sum(r["ok"] for r in rs) / n, "mean_checks": sum(r["checks"] for r in rs) / n,
            "mean_ms": 1000 * sum(r["s"] for r in rs) / n,
            "verify_failures": sum(r["found"] and not r["ok"] for r in rs)}


def one(seed):
    rv = random.Random(seed * 7)
    suite = S.suite(seed, PRE["benchmark"]["tasks_per_topology_per_seed"])
    # training data: separate seed, training topologies only
    tr = [S.poly_of(e) for topo, _, e in S.suite(seed + 1000, 40) if topo in TRAIN_TOPO]
    depth_of = lambda g: 6
    out = {"seed": seed}
    rankers = {}
    for mode in ("C", "D"):
        t = time.perf_counter()
        ex, charged = S.collect_examples(mode, tr, depth_of)
        rankers[mode] = S.Ranker.train(ex)
        out[f"train_{mode}"] = {"examples": len(ex), "positives": int(sum(y for _, y in ex)),
                                "charged_checks": charged, "seconds": round(time.perf_counter() - t, 1)}
    arms = {"A": None,
            "B": lambda: S.Constructor("B", cap=CAP),
            "C": lambda: S.Constructor("C", cap=CAP),
            "D": lambda: S.Constructor("D", cap=CAP),
            "E": lambda: S.Constructor("C", order=rankers["C"], cap=CAP),
            "F": lambda: S.Constructor("D", order=rankers["D"], cap=CAP),
            "H": lambda: S.Constructor("D", order="heuristic", cap=CAP),
            "Hc": lambda: S.Constructor("C", order="heuristic", cap=CAP)}   # extra, non-gating
    res = {}
    for name, ctor in arms.items():
        rows = arm_run(name, ctor, suite, rv)
        res[name] = {"all": summarize(rows), "chain": summarize(rows, {"chain"}),
                     "nonchain": summarize(rows, {"balanced2", "balanced3", "irregular", "shared"}),
                     "heldout": summarize(rows, HELD),
                     "by_topo": {t: summarize(rows, {t}) for t in sorted({r["topo"] for r in rows})},
                     "extra_ops_mean": (sum(r["ops"] - r["gen_ops"] for r in rows if r["ok"]) /
                                        max(1, sum(r["ok"] for r in rows)))}
        print(seed, name, json.dumps(res[name]["heldout"]), flush=True)
    out["arms"] = res
    return out


def gates(runs):
    v = {"R8b-Q": [], "R8b-MATH": [], "R8b-LEARN": [], "R8b-ECON": [], "R8b-INT": []}
    detail = []
    for r in runs:
        a = r["arms"]
        ch = a["B"]["chain"]
        v["R8b-Q"].append(ch["coverage"] == 1.0 and ch["verify_failures"] == 0)
        v["R8b-MATH"].append(max(a["C"]["nonchain"]["coverage"], a["D"]["nonchain"]["coverage"]) >= a["B"]["nonchain"]["coverage"] + 0.05)
        strongest = max("BCD", key=lambda m: (a[m]["heldout"]["coverage"], -a[m]["heldout"]["mean_checks"]))
        sm = a[strongest]["heldout"]
        learned = max("EF", key=lambda m: (a[m]["heldout"]["coverage"], -a[m]["heldout"]["mean_checks"]))
        lm = a[learned]["heldout"]
        v["R8b-LEARN"].append(lm["coverage"] >= sm["coverage"] and lm["mean_checks"] <= 0.8 * sm["mean_checks"]
                              and lm["mean_checks"] <= 0.9 * a["H"]["heldout"]["mean_checks"])
        v["R8b-ECON"].append(lm["mean_ms"] <= sm["mean_ms"])
        v["R8b-INT"].append(all(a[m]["all"]["verify_failures"] == 0 for m in a))
        detail.append({"strongest_math": strongest, "learned": learned})
    return {k: {"per_seed": x, "pass": all(x)} for k, x in v.items()}, detail


if __name__ == "__main__":
    runs = []
    for s in PRE["benchmark"]["fresh_seeds"]:
        runs.append(one(s))
        (ROOT / "results" / "r8b.json").write_text(json.dumps({"runs": runs}, indent=2))
    g, d = gates(runs)
    (ROOT / "results" / "r8b.json").write_text(json.dumps({"runs": runs, "gates": g, "detail": d}, indent=2))
    print(json.dumps(g)); print(json.dumps(d))
