"""E1c budget probe: 1 seed, state_conditioned, 8000 updates. Tests whether budget
alone closes the answer-only gap (expectation: no — combinatorial argument)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch


def main() -> None:
    torch.set_num_threads(1)
    from ldgn.memory import Codebook
    from ldgn.tasks import generate_tcc4_counterfactual_pairs, generate_tcc4_primary
    from ldgn.train import TrainConfig, train_policy_gradient
    from ldgn.types import DEFAULT_D
    from ldgn.diagnostics import evaluate_counterfactual_pairs, evaluate_policy

    t0 = time.perf_counter()
    cfg = TrainConfig(task="TCC-4", arm="state_conditioned", seed=201, updates=8000, D=DEFAULT_D)  # type: ignore[arg-type]
    policy, _, _, rewards = train_policy_gradient(cfg)
    cb = Codebook.create(D=DEFAULT_D, seed=42)
    out = {}
    for L in (64, 256):
        eps, _ = generate_tcc4_primary(length=L, num_episodes=256, seed=770000 + L)
        m = evaluate_policy(policy, eps, cb, D=DEFAULT_D)
        out[L] = round(m.balanced_accuracy, 4)
    pairs = generate_tcc4_counterfactual_pairs(length=256, num_pairs=128, seed=880256)
    cf = evaluate_counterfactual_pairs(policy, pairs, cb, D=DEFAULT_D)
    print(f"probe8000 bal={out} cf={cf:.4f} rew_end={rewards[-1]:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    Path("results/e1c_probe8000.json").write_text(json.dumps(
        {"bal": out, "cf": cf, "rew_end": rewards[-1]}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
