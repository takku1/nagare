"""E1a: TCC-2 trace policy + TCC-0/1 smoke (parallel, unbuffered progress)."""

from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch


def job(task: str) -> dict:
    torch.set_num_threads(1)
    from ldgn.diagnostics import evaluate_policy
    from ldgn.memory import Codebook
    from ldgn.tasks import generate_tcc012_batch
    from ldgn.train import TrainConfig, train_trace_supervised
    from ldgn.types import DEFAULT_D

    updates = 500 if task == "TCC-2" else 300
    t0 = time.perf_counter()
    cfg = TrainConfig(task=task, arm="state_conditioned", seed=1, updates=updates, D=DEFAULT_D)
    policy, cb, losses = train_trace_supervised(cfg)
    eps, _ = generate_tcc012_batch(task, length=256, num_episodes=256, seed=9001)
    m = evaluate_policy(policy, eps, cb, D=DEFAULT_D)
    dt = time.perf_counter() - t0
    print(f"{task}: bal={m.balanced_accuracy:.4f} ord={m.ordinary_accuracy:.4f} "
          f"empty_rec={m.empty_recall:.4f} nonempty={m.nonempty_accuracy:.4f} "
          f"fail={m.budget_failures} loss_end={losses[-1]:.4f} ({dt:.0f}s)", flush=True)
    return {"task": task, "bal": m.balanced_accuracy, "ord": m.ordinary_accuracy,
            "empty_rec": m.empty_recall, "nonempty": m.nonempty_accuracy,
            "fail": m.budget_failures, "loss_end": losses[-1]}


def main() -> None:
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as ex:
        for f in as_completed([ex.submit(job, t) for t in ("TCC-0", "TCC-1", "TCC-2")]):
            f.result()


if __name__ == "__main__":
    main()
