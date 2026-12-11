"""E1c answer-only: parallel dev + confirm. Fresh REINFORCE from scratch per (arm, seed).

Seeds: dev 201-205, confirm 301-320, paired across arms, frozen per stage.
Saves checkpoints + metrics. Same gates as E1b + paired advantage over the
answer-only token control.
"""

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
    from ldgn.train import TrainConfig, train_policy_gradient
    from ldgn.types import DEFAULT_D

    arm, seed, tag, eval_n, lengths = cfg
    t0 = time.perf_counter()
    tcfg = TrainConfig(task="TCC-4", arm=arm, seed=seed, updates=2000, D=DEFAULT_D)  # type: ignore[arg-type]
    policy, _, _, rewards = train_policy_gradient(tcfg)
    torch.save(policy.state_dict(), Path(f"results/{tag}_{arm}_seed{seed}.pt"))
    cb = Codebook.create(D=DEFAULT_D, seed=42)
    row: dict = {}
    for L in lengths:
        eps, _ = generate_tcc4_primary(length=L, num_episodes=eval_n, seed=770000 + L)
        m = evaluate_policy(policy, eps, cb, D=DEFAULT_D)
        row[str(L)] = {"bal": round(m.balanced_accuracy, 4), "wprec": m.write_precision,
                       "wrec": m.write_recall, "bf": m.budget_failures}
    pairs = generate_tcc4_counterfactual_pairs(length=256, num_pairs=128, seed=880256)
    cf = evaluate_counterfactual_pairs(policy, pairs, cb, D=DEFAULT_D)
    dt = time.perf_counter() - t0
    print(f"done {tag} {arm} seed={seed} bal256={row['256']['bal']} cf={cf:.4f} ({dt:.0f}s)", flush=True)
    return {"arm": arm, "seed": seed, "per_length": row, "cf": round(cf, 4),
            "rew_end": round(float(rewards[-1]), 4), "elapsed": round(dt)}


def run_stage(tag: str, seeds: list, eval_n: int, lengths: tuple, workers: int) -> None:
    from ldgn.qualify import paired_bootstrap_ci

    jobs = [(a, s, tag, eval_n, lengths) for a in ("state_conditioned", "token_only") for s in seeds]
    out: list = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for f in as_completed([ex.submit(job, j) for j in jobs]):
            out.append(f.result())
    out.sort(key=lambda r: (r["arm"], r["seed"]))
    Path(f"results/{tag}_metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    sc = [r["per_length"]["256"]["bal"] for r in out if r["arm"] == "state_conditioned"]
    to = [r["per_length"]["256"]["bal"] for r in out if r["arm"] == "token_only"]
    if len(sc) >= 2:
        d, lo, hi = paired_bootstrap_ci(sc, to)
        print(f"{tag} paired (state-token) @ L=256: mean={d:.4f} CI=[{lo:.4f},{hi:.4f}]")
    print(f"{tag} means: " + str({a: round(float(np.mean([r['per_length']['256']['bal'] for r in out if r['arm'] == a])), 4) for a in ('state_conditioned', 'token_only')}))


if __name__ == "__main__":
    import sys
    stage = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if stage == "dev":
        run_stage("e1c_dev", [201, 202, 203, 204, 205], 256, (64, 128, 256, 512), 10)
    elif stage == "confirm":
        run_stage("e1c_confirm", list(range(301, 321)), 1024, (64, 128, 256, 512), 12)
    else:
        raise ValueError(stage)
