"""E1b confirmation: 20 fresh seeds (101-120), spec training, eval L=64/128/256/512.

Each job trains one (arm, seed) trace policy and evaluates the SAME model at
all four lengths (1024 episodes/length) plus counterfactual pairs at L=256.
Saves checkpoints + per-job metrics; aggregates paired stats with Holm.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

CONFIRM_ARMS = ("state_conditioned", "token_only", "mask_only")
CONFIRM_SEEDS = list(range(101, 121))
EVAL_LENGTHS = (64, 128, 256, 512)


def job(cfg) -> dict:
    torch.set_num_threads(1)
    from ldgn.diagnostics import evaluate_counterfactual_pairs, evaluate_policy
    from ldgn.memory import Codebook
    from ldgn.tasks import generate_tcc4_counterfactual_pairs, generate_tcc4_primary
    from ldgn.train import TrainConfig, train_trace_supervised
    from ldgn.types import DEFAULT_D

    arm, seed = cfg
    t0 = time.perf_counter()
    tcfg = TrainConfig(task="TCC-4", arm=arm, seed=seed, updates=2000, D=DEFAULT_D)  # type: ignore[arg-type]
    policy, _, losses = train_trace_supervised(tcfg)
    ckpt = Path(f"results/e1b_confirm_{arm}_seed{seed}.pt")
    torch.save(policy.state_dict(), ckpt)

    cb = Codebook.create(D=DEFAULT_D, seed=42)
    per_length = {}
    for L in EVAL_LENGTHS:
        eps, _ = generate_tcc4_primary(length=L, num_episodes=1024, seed=770000 + L)
        m = evaluate_policy(policy, eps, cb, D=DEFAULT_D)
        per_length[str(L)] = {
            "bal": m.balanced_accuracy, "ord": m.ordinary_accuracy,
            "empty_rec": m.empty_recall, "nonempty": m.nonempty_accuracy,
            "wprec": m.write_precision, "wrec": m.write_recall,
            "fw": m.false_writes, "mw": m.missed_writes, "pe": m.payload_errors,
            "bf": m.budget_failures,
        }
    pairs = generate_tcc4_counterfactual_pairs(length=256, num_pairs=128, seed=880256)
    cf = evaluate_counterfactual_pairs(policy, pairs, cb, D=DEFAULT_D)
    dt = time.perf_counter() - t0
    print(f"done {arm} seed={seed} bal256={per_length['256']['bal']:.4f} cf={cf:.4f} ({dt:.0f}s)", flush=True)
    return {"arm": arm, "seed": seed, "per_length": per_length, "cf": cf,
            "loss_end": losses[-1], "elapsed": dt}


def main() -> None:
    jobs = [(a, s) for a in CONFIRM_ARMS for s in CONFIRM_SEEDS]
    results: dict = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=14, mp_context=ctx) as ex:
        for f in as_completed([ex.submit(job, j) for j in jobs]):
            r = f.result()
            results.setdefault(r["arm"], []).append(r)
    for arm in results:
        results[arm].sort(key=lambda r: r["seed"])
    Path("results/e1b_confirm_metrics.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    # Paired stats @ L=256 + Holm over the two prespecified contrasts
    from ldgn.qualify import paired_bootstrap_ci
    import math

    def bal(arm):
        return [r["per_length"]["256"]["bal"] for r in results[arm]]

    fam = {}
    for name, a, b in (("state-token", "state_conditioned", "token_only"),
                       ("state-mask", "state_conditioned", "mask_only")):
        d, lo, hi = paired_bootstrap_ci(bal(a), bal(b))
        n = len(bal(a))
        # permutation p (paired sign-flip), Holm over 2 contrasts
        rng = np.random.default_rng(0)
        diff = np.asarray(bal(a)) - np.asarray(bal(b))
        obs = abs(diff.mean())
        perms = np.abs((np.where(rng.random((20000, n)) < 0.5, -1.0, 1.0) * diff).mean(axis=1))
        p = float((np.sum(perms >= obs) + 1) / (20000 + 1))
        fam[name] = {"mean": d, "ci": [lo, hi], "p_raw": p}
    ordered = sorted(fam.items(), key=lambda kv: kv[1]["p_raw"])
    for i, (name, v) in enumerate(ordered):
        v["p_holm"] = min(1.0, (len(ordered) - i) * v["p_raw"])
    print(json.dumps({"paired_L256": fam,
                      "means": {a: float(np.mean(bal(a))) for a in results}}, indent=1))


if __name__ == "__main__":
    main()
