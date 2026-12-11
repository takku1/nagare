"""GRU baseline: dev (seeds 1-5) + confirm (seeds 101-120), eval L=64/128/256/512.

Same external tokens and final labels, final CE over 17 classes, same update
budget/curriculum family. Supervision-matched comparison is vs E1c answer-only;
E1b comparison is explicitly privileged (traces vs labels only).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch


def job(cfg) -> dict:
    from ldgn.bench.env import configure_threads
    configure_threads()
    torch.set_num_threads(1)
    from ldgn.baseline_gru import GRUConfig, evaluate_gru, train_gru
    from ldgn.tasks import generate_tcc4_primary

    seed, tag = cfg
    t0 = time.perf_counter()
    model, losses = train_gru(GRUConfig(seed=seed, updates=2000))
    torch.save(model.state_dict(), Path(f"results/{tag}_gru_seed{seed}.pt"))
    row = {}
    for L in (64, 128, 256, 512):
        eps, _ = generate_tcc4_primary(length=L, num_episodes=1024, seed=770000 + L)
        row[str(L)] = evaluate_gru(model, eps)
    dt = time.perf_counter() - t0
    print(f"done gru seed={seed} " + " ".join(f"L{L}={row[str(L)]['bal']:.4f}" for L in (64, 128, 256, 512)) + f" ({dt:.0f}s)", flush=True)
    return {"seed": seed, "per_length": row, "loss_end": losses[-1], "elapsed": dt}


def main() -> None:
    jobs = [(s, "gru_dev") for s in (1, 2, 3, 4, 5)]
    jobs += [(s, "gru_confirm") for s in range(101, 121)]
    out: list = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as ex:
        for f in as_completed([ex.submit(job, j) for j in jobs]):
            out.append(f.result())
    out.sort(key=lambda r: r["seed"])
    Path("results/gru_metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
