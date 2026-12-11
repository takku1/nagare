"""P-ECON: library-enabled vs no-library uniform search on a motif-rich stream.

Every task gets the same charged-unit budget. Library arm: after each accepted
episode, extract -> generalize -> contract -> qualify (charged) -> probation; the
library snapshot joins the generator for later tasks. All discovery,
qualification and the larger branching factor are charged."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uca import fabric as F, library as L  # noqa: E402

PRE = json.loads((ROOT / "experiments" / "preregistration.json").read_text())
QUAL_COST = 200          # charged units per qualification attempt (declared)
TASK_BUDGET = 20000      # charged units per task, both arms
N_TASKS = 150


def run_arm(tasks, seed, use_library):
    lib = L.Library(probation_uses=10)
    charged = succ = 0
    for ti, t in enumerate(tasks):
        spent, k, done = 0, 0, False
        while spent < TASK_BUDGET and not done:
            snap = lib.snapshot() if use_library else []
            r = F.run_episode(t, "uniform", seed=seed * 10**7 + ti * 10**4 + k, steps=12,
                              library=snap, budget=TASK_BUDGET - spent)
            spent += r.charged; k += 1
            if r.success:
                done = True
                used = r.contributing.get("out", ("",))[0]
                if use_library and used in lib.entries:
                    lib.record_use(used, saving=1.0)
                elif use_library:
                    cand = L.extract(r.contributing)
                    if cand is not None:
                        spent += QUAL_COST
                        lib.admit(cand, qualification_cost=QUAL_COST / 1000)
        charged += spent; succ += done
    return {"success": succ / len(tasks), "charged": charged,
            "success_per_10k_units": 1e4 * succ / charged,
            "library": {n: e.tier for n, e in lib.entries.items()}}


def main():
    out = []
    for seed in PRE["heldout"]["seeds"]:
        rng = random.Random(500 + seed)
        motifs = rng.sample(F.all_combos(), 3)
        tasks = [F.sample_task(rng, motifs) for _ in range(N_TASKS)]
        a = run_arm(tasks, seed, False); b = run_arm(tasks, seed, True)
        ratio = b["success_per_10k_units"] / max(a["success_per_10k_units"], 1e-12)
        row = {"seed": seed, "motifs": motifs, "no_library": a, "library": b, "ratio": ratio}
        print(json.dumps(row), flush=True); out.append(row)
    th = PRE["thresholds"]["P-ECON"]["success_per_unit_ratio_min"]
    res = {"runs": out, "P-ECON": {"per_seed": [r["ratio"] >= th for r in out],
                                   "pass": all(r["ratio"] >= th for r in out)}}
    (ROOT / "results" / "library_rev6.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["P-ECON"]))


if __name__ == "__main__":
    main()
