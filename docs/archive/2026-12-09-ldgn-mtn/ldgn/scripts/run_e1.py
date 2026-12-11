"""Run E1a (TCC-0/1/2 smoke) and E1b (TCC-4 dev seeds) per LDGN 2.1 protocol."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ldgn.catalog import CATALOG, CATALOG_SIZE, catalog_hash
from ldgn.diagnostics import (
    evaluate_counterfactual_pairs,
    evaluate_fixed_shortcuts,
    evaluate_policy,
)
from ldgn.orchestrator import FEATURE_WIDTH, feature_schema_hash
from ldgn.qualify import paired_bootstrap_ci
from ldgn.tasks import (
    generate_tcc012_batch,
    generate_tcc4_counterfactual_pairs,
    generate_tcc4_primary,
)
from ldgn.train import TrainConfig, train_trace_supervised
from ldgn.types import DEFAULT_B, DEFAULT_D, DEFAULT_S, TOKEN_TYPE_LIST


def save_manifest(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": "2.1.0",
        "A": CATALOG_SIZE,
        "F": FEATURE_WIDTH,
        "V": len(TOKEN_TYPE_LIST),
        "param_count": len(TOKEN_TYPE_LIST) * CATALOG_SIZE + CATALOG_SIZE * (FEATURE_WIDTH + 1),
        "catalog_hash": catalog_hash(CATALOG),
        "feature_schema_hash": feature_schema_hash(),
        "B": DEFAULT_B,
        "S": DEFAULT_S,
        "D": DEFAULT_D,
        "dev_seeds": [1, 2, 3, 4, 5],
        "eval_lengths": [64, 128, 256, 512],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_e1a() -> None:
    print("=== E1a: TCC-2 Trace Policy + TCC-0/1 Smoke ===")
    for task in ("TCC-0", "TCC-1", "TCC-2"):
        updates = 300 if task != "TCC-2" else 500
        cfg = TrainConfig(task=task, arm="state_conditioned", seed=1, updates=updates, D=DEFAULT_D)
        t0 = time.perf_counter()
        policy, cb, losses = train_trace_supervised(cfg)
        dt = time.perf_counter() - t0
        eval_eps, _ = generate_tcc012_batch(task, length=256, num_episodes=256, seed=9001)
        m = evaluate_policy(policy, eval_eps, cb, D=DEFAULT_D)
        print(
            f"{task}: bal_acc={m.balanced_accuracy:.4f} ord_acc={m.ordinary_accuracy:.4f} "
            f"empty_rec={m.empty_recall:.4f} non_empty={m.nonempty_accuracy:.4f} "
            f"fail={m.budget_failures} loss_end={losses[-1]:.4f} ({dt:.2f}s)"
        )


def run_e1b(seeds: list[int], updates: int = 2000, eval_n: int = 256) -> dict:
    print(f"\n=== E1b: TCC-4 Trace-Supervised (seeds={seeds}, updates={updates}, eval_n={eval_n}) ===")
    arms = ["state_conditioned", "token_only", "mask_only"]
    results: dict = {arm: [] for arm in arms}
    cf_results: dict = {arm: [] for arm in arms}

    eval_eps_256, _ = generate_tcc4_primary(length=256, num_episodes=eval_n, seed=770256)
    cf_pairs_256 = generate_tcc4_counterfactual_pairs(length=256, num_pairs=128, seed=880256)
    shortcuts = evaluate_fixed_shortcuts(eval_eps_256)
    print("Fixed shortcuts @ L=256:", {k: round(v, 4) for k, v in shortcuts.items()})

    for seed in seeds:
        for arm in arms:
            cfg = TrainConfig(task="TCC-4", arm=arm, seed=seed, updates=updates, D=DEFAULT_D)  # type: ignore[arg-type]
            t0 = time.perf_counter()
            policy, cb, losses = train_trace_supervised(cfg)
            dt = time.perf_counter() - t0
            m = evaluate_policy(policy, eval_eps_256, cb, D=DEFAULT_D)
            cf = evaluate_counterfactual_pairs(policy, cf_pairs_256, cb, D=DEFAULT_D)
            results[arm].append(m.balanced_accuracy)
            cf_results[arm].append(cf)
            wp = f"{m.write_precision:.4f}" if m.write_precision is not None else "None"
            wr = f"{m.write_recall:.4f}" if m.write_recall is not None else "None"
            print(
                f"seed={seed} arm={arm:17s} bal={m.balanced_accuracy:.4f} "
                f"w_prec={wp} w_rec={wr} cf={cf:.4f} "
                f"fw={m.false_writes} mw={m.missed_writes} pe={m.payload_errors} "
                f"bf={m.budget_failures} loss={losses[-1]:.4f} ({dt:.2f}s)"
            )

    if len(seeds) >= 2:
        diff, lo, hi = paired_bootstrap_ci(results["state_conditioned"], results["token_only"])
        print(
            f"\nPaired (state_conditioned - token_only) @ L=256: "
            f"mean={diff:.4f}, 95% CI=[{lo:.4f}, {hi:.4f}]"
        )
        print(
            f"Mean bal_acc: state_cond={np.mean(results['state_conditioned']):.4f}, "
            f"token_only={np.mean(results['token_only']):.4f}, "
            f"mask_only={np.mean(results['mask_only']):.4f}"
        )
        print(
            f"Mean CF pair success: state_cond={np.mean(cf_results['state_conditioned']):.4f}, "
            f"token_only={np.mean(cf_results['token_only']):.4f}"
        )
    return {"results": results, "cf": cf_results, "shortcuts": shortcuts}


if __name__ == "__main__":
    m_cfg = save_manifest(Path("configs"))
    save_manifest(Path("results"))
    print(
        f"Frozen manifest: A={m_cfg['A']}, F={m_cfg['F']}, V={m_cfg['V']}, "
        f"params={m_cfg['param_count']}"
    )
    run_e1a()
    out = run_e1b(seeds=[1, 2, 3, 4, 5], updates=2000, eval_n=256)
    Path("results/e1b_dev_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
