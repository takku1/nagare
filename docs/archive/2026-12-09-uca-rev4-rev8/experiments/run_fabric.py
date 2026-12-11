"""Rev6 fabric protocol: P-GEN, P-L3, P-COMM, P-DIST over preregistered seeds.

Config is frozen as of preregistration; no tuning against held-out tasks."""
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uca import fabric as F, fabric_torch as FT  # noqa: E402

PRE = json.loads((ROOT / "experiments" / "preregistration.json").read_text())
HELD = [tuple(c) for c in PRE["heldout"]["expression_combos_heldout"]]
SEEDS = PRE["heldout"]["seeds"]


def gen_metrics(tasks):
    branching, prec_hits, cands_n = [], 0, 0
    for t in tasks:
        r = F.run_episode(t, "oracle", seed=0)
        used = set(r.contributing.values())
        for ids in (set(F.INPUTS), set(F.INPUTS) | {"t0"}):
            for sl in F.SLOTS:
                c = F.generate(ids, sl, [])
                branching.append(len(c)); cands_n += len(c)
                prec_hits += sum(x in used for x in c)
    return {"recall": F.success_rate(tasks, "oracle"), "precision": prec_hits / cands_n,
            "branching_mean": sum(branching) / len(branching),
            "random_selection_success": F.success_rate(tasks, "uniform"),
            "oracle_selection_success": F.success_rate(tasks, "oracle")}


def credit(test, M, mask, comm):
    D = {sl: 0.0 for sl in F.SLOTS}
    for i, t in enumerate(test):
        base = F.run_episode(t, "learned", params=M, seed=i, mask=mask, comm=comm).success
        for sl in F.SLOTS:
            D[sl] += base - F.run_episode(t, "learned", params=M, seed=i, mask=mask, comm=comm, knockout=sl).success
    return {k: v / len(test) for k, v in D.items()}


def one_seed(seed):
    t0 = time.time()
    rng = random.Random(seed)
    tc = [c for c in F.all_combos() if c not in HELD]
    train = [F.sample_task(rng, tc) for _ in range(200)]
    test = [F.sample_task(rng, HELD) for _ in range(120)]
    shuf = [F.sample_task(random.Random(10**6 + seed * 1000 + i), HELD) for i in range(len(test))]
    data, spent = F.collect_traces(train, seed=seed)
    out = {"seed": seed, "train_traces": len(data), "search_episodes": spent,
           "uniform": F.success_rate(test, "uniform"), "oracle": F.success_rate(test, "oracle")}
    out["untrained"] = F.success_rate(test, "learned", params=FT.TorchFabric(seed=seed + 100).eval(), mask="split")
    for name, mask, comm in [("own_comm", "own", "on"), ("split_comm", "split", "on"),
                             ("split_nocomm", "split", "off"), ("central_full", "full", "off")]:
        M = FT.train(data, mask=mask, comm=comm, seed=seed)
        out[name] = F.success_rate(test, "learned", params=M, mask=mask, comm=comm)
        if name == "split_comm":
            out["split_shuffled"] = sum(
                F.run_episode(x, "learned", params=M, seed=i, mask=mask, comm="shuffle", shuffle_task=shuf[i]).success
                for i, x in enumerate(test)) / len(test)
            out["credit_split_comm"] = credit(test, M, mask, comm)
            out["train_in_dist_split_comm"] = F.success_rate(train[:120], "learned", params=M, mask=mask, comm=comm)
    out["gen"] = gen_metrics(test)
    out["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(out), flush=True)
    return out


def verdicts(runs):
    th = PRE["thresholds"]
    ok_l3 = [r["own_comm"] >= th["P-L3"]["heldout_success_min"] and
             r["own_comm"] >= th["P-L3"]["ratio_vs_controls_min"] * max(r["uniform"], r["untrained"], th["P-L3"]["floor"])
             for r in runs]
    m = th["P-COMM"]["margin_vs_nocomm_and_shuffled"]
    ok_comm = [r["split_comm"] - max(r["split_nocomm"], r["split_shuffled"]) >= m for r in runs]
    dist = []
    for r in runs:
        d = r["split_comm"] - r["central_full"]
        dist.append("advantage" if d >= th["P-DIST"]["advantage_margin"] else
                    "non-inferior" if d > -th["P-DIST"]["noninferiority_margin"] else "inferior")
    return {"P-GEN": all(r["gen"]["recall"] == 1.0 for r in runs),
            "P-L3": {"per_seed": ok_l3, "pass": all(ok_l3)},
            "P-COMM": {"per_seed": ok_comm, "pass": all(ok_comm)},
            "P-DIST": {"per_seed": dist,
                       "verdict": dist[0] if len(set(dist)) == 1 else "mixed"}}


if __name__ == "__main__":
    runs = [one_seed(s) for s in SEEDS]
    res = {"runs": runs, "verdicts": verdicts(runs)}
    (ROOT / "results" / "fabric_rev6.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["verdicts"], indent=2))
