"""E1b dev (parallel): 5 seeds x 3 arms, spec 2000 updates, eval L=256 + CF pairs."""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch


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
    cb = Codebook.create(D=DEFAULT_D, seed=42)
    eps, _ = generate_tcc4_primary(length=256, num_episodes=256, seed=770256)
    m = evaluate_policy(policy, eps, cb, D=DEFAULT_D)
    pairs = generate_tcc4_counterfactual_pairs(length=256, num_pairs=128, seed=880256)
    cf = evaluate_counterfactual_pairs(policy, pairs, cb, D=DEFAULT_D)
    dt = time.perf_counter() - t0
    print(f"done {arm} seed={seed} bal={m.balanced_accuracy:.4f} cf={cf:.4f} ({dt:.0f}s)", flush=True)
    return {"arm": arm, "seed": seed,
            "bal": m.balanced_accuracy, "ord": m.ordinary_accuracy,
            "wprec": m.write_precision, "wrec": m.write_recall,
            "cf": cf, "fw": m.false_writes, "mw": m.missed_writes,
            "bf": m.budget_failures, "loss_end": losses[-1], "elapsed": dt}


def main() -> None:
    from ldgn.qualify import paired_bootstrap_ci

    jobs = [(a, s) for a in ("state_conditioned", "token_only", "mask_only") for s in (1, 2, 3, 4, 5)]
    results: dict = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=14, mp_context=ctx) as ex:
        for f in as_completed([ex.submit(job, j) for j in jobs]):
            r = f.result()
            results.setdefault(r["arm"], []).append(r)
    for arm in results:
        results[arm].sort(key=lambda r: r["seed"])
    Path("results/e1b_dev_metrics.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    sc = [r["bal"] for r in results["state_conditioned"]]
    to = [r["bal"] for r in results["token_only"]]
    d, lo, hi = paired_bootstrap_ci(sc, to)
    print(f"\nPaired (state-token) @ L=256: mean={d:.4f} CI=[{lo:.4f},{hi:.4f}]")
    print(f"means: { {a: round(float(np.mean([r['bal'] for r in rs])), 4) for a, rs in results.items()} }")
    print(f"mean CF: { {a: round(float(np.mean([r['cf'] for r in rs])), 4) for a, rs in results.items()} }")


if __name__ == "__main__":
    main()
