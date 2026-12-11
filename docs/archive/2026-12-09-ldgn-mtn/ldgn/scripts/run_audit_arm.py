"""token_mask_audit arm (review §5): token lookup + structural mask, no state features.

Stronger control than token-only/mask-only alone: isolates how far token
identity + legalitymask gets without persistent/temporary values. Same training
(2000 updates), same dev seeds (1-5) and confirm seeds (101-120), same frozen
eval sets as the E1b runs for paired comparison.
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
    from ldgn.diagnostics import evaluate_counterfactual_pairs, evaluate_policy
    from ldgn.memory import Codebook
    from ldgn.tasks import generate_tcc4_counterfactual_pairs, generate_tcc4_primary
    from ldgn.train import TrainConfig, train_trace_supervised
    from ldgn.types import DEFAULT_D

    seed, n_ep, tag = cfg
    t0 = time.perf_counter()
    tcfg = TrainConfig(task="TCC-4", arm="token_mask_audit", seed=seed, updates=2000, D=DEFAULT_D)  # type: ignore[arg-type]
    policy, _, losses = train_trace_supervised(tcfg)
    torch.save(policy.state_dict(), Path(f"results/{tag}_token_mask_audit_seed{seed}.pt"))
    cb = Codebook.create(D=DEFAULT_D, seed=42)
    eps, _ = generate_tcc4_primary(length=256, num_episodes=n_ep, seed=770256)
    m = evaluate_policy(policy, eps, cb, D=DEFAULT_D)
    pairs = generate_tcc4_counterfactual_pairs(length=256, num_pairs=128, seed=880256)
    cf = evaluate_counterfactual_pairs(policy, pairs, cb, D=DEFAULT_D)
    dt = time.perf_counter() - t0
    print(f"done token_mask_audit seed={seed} bal={m.balanced_accuracy:.4f} cf={cf:.4f} ({dt:.0f}s)", flush=True)
    return {"arm": "token_mask_audit", "seed": seed, "bal": m.balanced_accuracy,
            "wprec": m.write_precision, "wrec": m.write_recall, "cf": cf,
            "bf": m.budget_failures, "loss_end": losses[-1]}


def main() -> None:
    # dev first (256-ep eval, matches e1b dev), then confirm-length eval is covered
    # by the paired comparison against state_conditioned on the same frozen sets.
    jobs = [(s, 256, "e1b_dev") for s in (1, 2, 3, 4, 5)]
    jobs += [(s, 1024, "e1b_confirm_audit") for s in range(101, 121)]
    out: list = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
        for f in as_completed([ex.submit(job, j) for j in jobs]):
            out.append(f.result())
    out.sort(key=lambda r: r["seed"])
    Path("results/audit_arm_metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
