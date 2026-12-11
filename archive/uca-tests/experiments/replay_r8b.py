"""R8b per-task replay on the rev10 runner (closes rev10 Section 12 item 1).

Same seeds, suites, training data, ranker training and arms as the sealed run
(results/r8b_original.json). Rows go to results/r8b_rows.jsonl as they are produced;
rerunning resumes. Gates come from uca.lab.analysis.gates_r8b, which applies the
preregistered acceptance (exact identity, <= op budget).

  py experiments/replay_r8b.py [--mem-mb 6000] [--skip-F]

--skip-F omits arm F (bidirectional + learned ordering). Its ranker training is the
memory and time hog (3.6e7 checks per seed), and F decides no gate on the sealed data
(the strongest learned arm was E on every seed). Omitting it is reported.
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uca import synth as S  # noqa: E402
from uca.lab import analysis as A  # noqa: E402
from uca.lab.runner import MemoryCeiling, code_hash, load, run  # noqa: E402

PRE = json.loads((ROOT / "experiments" / "preregistration_r8b.json").read_text())
CAP = PRE["benchmark"]["check_cap_per_task"]
TRAIN_TOPO = {"chain", "balanced2"}
OUT = ROOT / "results" / "r8b_rows.jsonl"


def units(seed, arms):
    suite = S.suite(seed, PRE["benchmark"]["tasks_per_topology_per_seed"])
    rankers = {}

    def ranker(mode):
        if mode not in rankers:
            tr = [S.poly_of(e) for topo, _, e in S.suite(seed + 1000, 40) if topo in TRAIN_TOPO]
            rankers[mode] = S.Ranker.train(S.collect_examples(mode, tr, lambda g: 6)[0])
        return rankers[mode]

    ctor = {"B": lambda: S.Constructor("B", cap=CAP), "C": lambda: S.Constructor("C", cap=CAP),
            "D": lambda: S.Constructor("D", cap=CAP),
            "E": lambda: S.Constructor("C", order=ranker("C"), cap=CAP),
            "F": lambda: S.Constructor("D", order=ranker("D"), cap=CAP),
            "H": lambda: S.Constructor("D", order="heuristic", cap=CAP),
            "Hc": lambda: S.Constructor("C", order="heuristic", cap=CAP)}
    for arm in arms:
        for i, (topo, _, e) in enumerate(suite):
            def thunk(arm=arm, topo=topo, e=e, i=i):
                G = S.poly_of(e)
                if arm == "A":
                    x, c = S.forward_search(G, CAP)
                else:
                    x, c = ctor[arm]().run(G, S.n_ops(e) + 1)
                exact = x is not None and S.verify(x, G, random.Random(seed * 100003 + i))
                return {"seed": seed, "arm": arm, "topo": topo, "found": x is not None, "exact": exact,
                        "ops": S.n_ops(x) if x is not None else None, "gen_ops": S.n_ops(e),
                        "checks": c, "cap_hit": x is None and c >= CAP}
            yield f"{seed}/{arm}/{i}", thunk


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem-mb", type=float, default=6000)
    ap.add_argument("--skip-F", action="store_true")
    a = ap.parse_args()
    arms = [x for x in ("A", "B", "C", "D", "E", "F", "H", "Hc") if not (a.skip_F and x == "F")]
    meta = {"code_hash": code_hash([ROOT / "uca" / "synth.py", ROOT / "uca" / "lab" / "analysis.py", Path(__file__)]),
            "arms": arms, "skip_F": a.skip_F}
    try:
        for s in PRE["benchmark"]["fresh_seeds"]:
            run(units(s, arms), OUT, mem_ceiling_mb=a.mem_mb,
                on_row=lambda r: None)
            print("seed", s, "done", flush=True)
    except MemoryCeiling as m:
        print("stopped cleanly:", m, "- rerun to resume", flush=True); sys.exit(3)
    rows = load(OUT)
    if a.skip_F:   # gate F out explicitly rather than silently: learned arm = E
        rows = [r for r in rows if r["arm"] != "F"] + [dict(r, arm="F", checks=10**9) for r in rows if r["arm"] == "E"]
    g = A.gates_r8b(rows, matched=True)
    summ = {s: {arm: {"heldout": A.summary(A.select(rows, s, arm, A.HELD)), "all": A.summary(A.select(rows, s, arm))}
                for arm in arms} for s in PRE["benchmark"]["fresh_seeds"]}
    (ROOT / "results" / "r8b_replay.json").write_text(json.dumps({"meta": meta, "gates": g, "summary": summ}, indent=2))
    print(json.dumps(g))
