"""Rev7 sealed-test run (preregistration_rev7.json). Run once.

Configs come from validation sweeps via the preregistered selection rule."""
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uca import fabric as F, fabric_torch as FT, fabric_token as T  # noqa: E402

PRE = json.loads((ROOT / "experiments" / "preregistration_rev7.json").read_text())
SEALED = [tuple(c) for c in PRE["protocol"]["sealed_test_combos"]]
TRAIN6 = [c for c in F.all_combos() if c not in SEALED]
SEEDS = [10, 11, 12]


def select(log):
    rows = [json.loads(l) for l in (ROOT / "results" / log).read_text().splitlines() if l.startswith("{")]
    best = max(rows, key=lambda r: (r["val_mean"], -r.get("d", r.get("H", 0))))
    return best


def rate(tasks, M, mask, comm, steps=2, **kw):
    return sum(F.run_episode(t, "learned", params=M, seed=i, mask=mask, comm=comm, steps=steps, **kw).success
               for i, t in enumerate(tasks)) / len(tasks)


def one(seed, cfg_split, cfg_full, cfg_mlp):
    t0 = time.time()
    rng = random.Random(seed)
    train = [F.sample_task(rng, TRAIN6) for _ in range(300)]
    test = [F.sample_task(rng, SEALED) for _ in range(120)]
    shuf = [F.sample_task(random.Random(7 * 10**6 + seed * 1000 + i), SEALED) for i in range(len(test))]
    data, charged = F.collect_enumerated(train, label="contract")
    out = {"seed": seed, "label_charged_per_task": charged / len(train)}
    out["uniform_s2"] = sum(F.run_episode(t, "uniform", seed=i, steps=2).success for i, t in enumerate(test)) / len(test)
    out["uniform_s6"] = sum(F.run_episode(t, "uniform", seed=i, steps=6).success for i, t in enumerate(test)) / len(test)
    # deterministic routing reference (added after preregistration; reported, not gating):
    # declared obligation contracts + generator + a fixed first-satisfying rule
    out["routing_reference_s2"] = sum(F.run_episode(t, "oracle", seed=i, steps=2).success for i, t in enumerate(test)) / len(test)
    U = T.TokenFabric(d=cfg_split["d"], seed=seed + 100).eval()
    out["untrained_s2"] = rate(test, U, "split", "on")
    kw = lambda c: dict(epochs=c["epochs"], lr=c["lr"])
    M = T.train(T.TokenFabric(d=cfg_split["d"], seed=seed), data, mask="split", comm="on", seed=seed, **kw(cfg_split))
    out["token_split_comm_s2"] = rate(test, M, "split", "on")
    out["token_split_comm_s6"] = rate(test, M, "split", "on", steps=6)
    out["token_split_shuffled_s2"] = sum(F.run_episode(x, "learned", params=M, seed=i, mask="split", comm="shuffle",
                                                       shuffle_task=shuf[i], steps=2).success for i, x in enumerate(test)) / len(test)
    out["token_split_comm_rotate_s2"] = rate(test, M, "split", "on", arbitration="rotate")
    out["credit"] = {sl: sum(F.run_episode(x, "learned", params=M, seed=i, mask="split", steps=2).success -
                             F.run_episode(x, "learned", params=M, seed=i, mask="split", steps=2, knockout=sl).success
                             for i, x in enumerate(test)) / len(test) for sl in F.SLOTS}
    N = T.train(T.TokenFabric(d=cfg_split["d"], seed=seed), data, mask="split", comm="off", seed=seed, **kw(cfg_split))
    out["token_split_nocomm_s2"] = rate(test, N, "split", "off")
    C2 = T.train(T.TokenFabric(d=cfg_full["d"], seed=seed), data, mask="full", comm="off", seed=seed, **kw(cfg_full))
    out["C2_central_relational_s2"] = rate(test, C2, "full", "off")
    C1 = T.train(T.CentralMLP(H=cfg_mlp["H"], seed=seed), data, mask="full", comm="off", seed=seed, **kw(cfg_mlp))
    out["C1_central_mlp_s2"] = rate(test, C1, "full", "off")
    G = FT.train(data, mask="split", comm="on", seed=seed)
    out["gru_split_comm_s2"] = rate(test, G, "split", "on")
    out["params"] = {"token": M.n_params(), "C2": C2.n_params(), "C1": C1.n_params()}
    out["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(out), flush=True)
    return out


def verdicts(runs):
    th = PRE["thresholds"]
    l3 = [r["token_split_comm_s2"] >= th["P7-L3"]["heldout_success_min"] and
          r["token_split_comm_s2"] >= th["P7-L3"]["ratio_vs_strongest_control_min"] *
          max(r["uniform_s2"], r["untrained_s2"], th["P7-L3"]["floor"]) for r in runs]
    comm = [r["token_split_comm_s2"] - max(r["token_split_nocomm_s2"], r["token_split_shuffled_s2"]) for r in runs]
    dist = []
    for r in runs:
        d = r["token_split_comm_s2"] - max(r["C1_central_mlp_s2"], r["C2_central_relational_s2"])
        dist.append("advantage" if d >= 0.05 else "non-inferior" if d > -0.05 else "inferior")
    enc = [r["token_split_comm_s2"] - r["gru_split_comm_s2"] for r in runs]
    return {"P7-L3": {"per_seed": l3, "pass": all(l3)},
            "P7-COMM": {"margins": comm, "pass": all(m >= th["P7-COMM"]["margin"] for m in comm)},
            "P7-DIST": {"per_seed": dist, "verdict": dist[0] if len(set(dist)) == 1 else "mixed"},
            "P7-ENC": {"margins": enc, "pass": all(m >= th["P7-ENC"]["margin"] for m in enc)}}


if __name__ == "__main__":
    # Resumable: completed seeds are read back from results/rev7_sealed.log (one JSON line
    # per finished seed); unfinished seeds rerun from scratch (deterministic, never reported).
    log = ROOT / "results" / "rev7_sealed.log"
    done = {}
    if log.exists():
        for line in log.read_text().splitlines():
            if line.startswith('{"seed"'):
                r = json.loads(line); done[r["seed"]] = r
    cs, cf, cm = select("sweep_split.log"), select("sweep_full.log"), select("sweep_mlp.log")
    print(json.dumps({"selected": {"split": cs, "full": cf, "mlp": cm}, "resumed_seeds": sorted(done)}), flush=True)
    runs = [done[s] if s in done else one(s, cs, cf, cm) for s in SEEDS]
    res = {"selected": {"split": cs, "full": cf, "mlp": cm}, "runs": runs, "verdicts": verdicts(runs)}
    (ROOT / "results" / "rev7_sealed.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["verdicts"], indent=2))
