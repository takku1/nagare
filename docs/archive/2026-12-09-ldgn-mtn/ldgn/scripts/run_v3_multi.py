"""Trained multi-seed v3 screening, bounded to 6 workers.

Baselines are not rerun: comparisons use the saved screening policy files
(results/head2head_screening.json) and state supervision regimes explicitly.
Each job writes one JSON row immediately and resume is supported.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

TASKS = [('TCC-4', 512), ('TCC-1', 512), ('TCC-2', 512),
         ('recall-del', 64), ('recall-mqar', 64), ('recall-rep', 64)]
SEEDS = (1, 2, 3)


def job(cfg) -> dict:
    import torch
    from ldgn.bench.env import configure_threads
    configure_threads()
    torch.set_num_threads(1)
    from ldgn.v3 import SDConfig, evaluate_macro, _episodes_for, train_search_distill

    task, L, seed = cfg
    t0 = time.time()
    policy, cb, hist = train_search_distill(
        SDConfig(task=task, seed=seed, rounds=6, episodes_per_round=96,
                 beam_width=48, epochs=3, hidden=48)
    )
    eps = _episodes_for(task, L, 256, 91000 + L)
    score = evaluate_macro(policy, eps, cb)['balanced_accuracy']
    out = {"task": task, "seed": seed, "eval_length": L, "score": score,
           "params": policy.param_count(), "search_success": hist[-1]["search_success"],
           "elapsed": round(time.time() - t0, 1)}
    Path(f"results/v3multi_{task}_seed{seed}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("done", out, flush=True)
    return out


def main() -> None:
    jobs = [(t, L, s) for t, L in TASKS for s in SEEDS]
    Path("results/v3_multi.json").unlink(missing_ok=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
        for f in as_completed([ex.submit(job, j) for j in jobs]):
            f.result()


if __name__ == "__main__":
    main()
