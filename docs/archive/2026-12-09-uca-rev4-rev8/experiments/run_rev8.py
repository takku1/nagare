"""Rev8 sealed run (preregistration_rev8.json). Run once."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uca import fabric as F, fabric_token as T, construct as C  # noqa: E402

PRE = json.loads((ROOT / "experiments" / "preregistration_rev8.json").read_text())
SEALED = [("sub", "mul"), ("mul", "add"), ("add", "sub")]
TRAIN6 = [c for c in F.all_combos() if c not in SEALED]


def select(log):
    rows = [json.loads(l) for l in (ROOT / "results" / log).read_text().splitlines() if l.startswith("{")]
    return max(rows, key=lambda r: (r["val_mean"], -r["size"]))


def one(seed, cr, cm):
    rng = random.Random(seed)
    train = [F.sample_task(rng, TRAIN6) for _ in range(300)]
    test = [F.sample_task(rng, SEALED) for _ in range(120)]
    out = {"seed": seed}
    out["uniform_s2"] = sum(F.run_episode(t, "uniform", seed=i, steps=2).success for i, t in enumerate(test)) / len(test)
    dr, _ = F.collect_enumerated(train, label=cr["label"])
    R = T.train(C.PolyRelational(d=cr["size"], seed=seed), dr, mask=None, comm=None, epochs=cr["epochs"], lr=cr["lr"], seed=seed)
    dm, _ = F.collect_enumerated(train, label=cm["label"])
    M = T.train(C.PolyMLP(H=cm["size"], seed=seed), dm, mask=None, comm=None, epochs=cm["epochs"], lr=cm["lr"], seed=seed)
    out["relational_s2"] = F.success_rate(test, "learned", params=R, steps=2)
    out["mlp_s2"] = F.success_rate(test, "learned", params=M, steps=2)
    out["relational_in_dist_s2"] = F.success_rate([F.sample_task(rng, TRAIN6) for _ in range(120)], "learned", params=R, steps=2)
    out["econ"] = C.econ(test, R)
    out["params"] = {"relational": R.n_params(), "mlp": M.n_params()}
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    cr, cm = select("sweep_rev8_rel.log"), select("sweep_rev8_mlp.log")
    runs = [one(s, cr, cm) for s in (20, 21, 22)]
    th = PRE["thresholds"]
    v = {"R8-B4": [r["relational_s2"] >= th["R8-B4"]["heldout_min"] and
                   r["relational_s2"] >= th["R8-B4"]["ratio_vs_uniform_min"] * max(r["uniform_s2"], th["R8-B4"]["floor"]) for r in runs],
         "R8-REP": [r["relational_s2"] - r["mlp_s2"] >= th["R8-REP"]["margin"] for r in runs],
         "R8-ECON": [r["econ"]["speedup"] > 1.0 for r in runs]}
    v = {k: {"per_seed": x, "pass": all(x)} for k, x in v.items()}
    res = {"selected": {"relational": cr, "mlp": cm}, "runs": runs, "verdicts": v}
    (ROOT / "results" / "rev8_sealed.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(v))
