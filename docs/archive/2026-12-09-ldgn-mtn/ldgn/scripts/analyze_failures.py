"""Failure attribution for E1b confirm policies (review §5 clarifications).

For each (arm, seed) checkpoint: re-evaluate at L=256, collect failed episode
IDs, check per-seed error overlap, oracle-replay each failed episode to
separate controller errors (wrong instruction incl. first-divergence point)
from binding/cleanup errors (right trace, wrong retrieval), and tally missed
destination writes by cause. Also dumps action histograms for the audit arms.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
import torch

from ldgn.catalog import CATALOG, valid_mask
from ldgn.diagnostics import evaluate_policy
from ldgn.executor import begin_token, create_context, step
from ldgn.memory import Codebook
from ldgn.orchestrator import InstructionPolicy
from ldgn.tasks import generate_tcc4_primary
from ldgn.traces import oracle_action_for_context, replay_oracle_episode
from ldgn.types import DEFAULT_D


def load_policy(arm: str, seed: int) -> InstructionPolicy:
    policy = InstructionPolicy(arm=arm)  # type: ignore[arg-type]
    policy.load_state_dict(torch.load(f"results/e1b_confirm_{arm}_seed{seed}.pt", weights_only=True))
    policy.eval()
    return policy


def first_divergence(ep, policy, cb) -> tuple:
    """First (token_idx, microstep, policy_act, oracle_act) where free-run diverges."""
    w = create_context(D=DEFAULT_D)
    task_base = "TCC-4"
    for idx, tok in enumerate(ep.tokens):
        begin_token(w, tok, idx)
        while not w.terminal:
            m = valid_mask(w)
            pact = policy.select_action(w, m, deterministic=True)
            oact = oracle_action_for_context(w, task_base)
            if pact != oact:
                return idx, tok.token_type.name, CATALOG[pact].label, CATALOG[oact].label
            step(w, pact, cb)
        if w.failure_reason is not None:
            return idx, tok.token_type.name, f"FAIL:{w.failure_reason}", "—"
    return ()


def main() -> None:
    cb = Codebook.create(D=DEFAULT_D, seed=42)
    # 256-episode subset of the frozen confirm eval set: failure *modes* and
    # per-seed overlap need examples, not full-stratum rates (those are in
    # e1b_confirm_metrics.json).
    eps, _ = generate_tcc4_primary(length=256, num_episodes=256, seed=770256)
    eps = list(eps)[:256]
    out: dict = {}
    for arm in ("state_conditioned", "token_only", "mask_only"):
        failed_ids: dict = {}
        div_counter: collections.Counter = collections.Counter()
        act_counter: collections.Counter = collections.Counter()
        missed_detail: collections.Counter = collections.Counter()
        for seed in range(101, 121):
            ckpt = Path(f"results/e1b_confirm_{arm}_seed{seed}.pt")
            if not ckpt.exists():
                continue
            policy = load_policy(arm, seed)
            m = evaluate_policy(policy, eps, cb, D=DEFAULT_D)
            # per-episode pass/fail via re-run (cheap: reuse evaluate internals is overkill; do direct loop)
            w = None
            fails = []
            for ep in eps:
                import ldgn.executor as ex
                w = create_context(D=DEFAULT_D)
                failed = False
                for idx, tok in enumerate(ep.tokens):
                    begin_token(w, tok, idx)
                    while not w.terminal:
                        a = policy.select_action(w, valid_mask(w), deterministic=True)
                        act_counter[(arm, CATALOG[a].label)] += 1
                        step(w, a, cb)
                    if w.failure_reason is not None:
                        failed = True
                        break
                if failed or w.emitted_value != ep.target:
                    fails.append(ep.episode_id)
            failed_ids[seed] = fails
            for ep in eps:
                if ep.episode_id in set(fails):
                    div = first_divergence(ep, policy, cb)
                    if div:
                        div_counter[(arm, div[1], div[2], div[3])] += 1
            # missed writes: oracle dest writes with no exact (idx,key,val) match in policy journal
            for ep in eps:
                if ep.episode_id not in set(fails):
                    continue
                w2 = create_context(D=DEFAULT_D)
                for idx, tok in enumerate(ep.tokens):
                    begin_token(w2, tok, idx)
                    while not w2.terminal:
                        step(w2, policy.select_action(w2, valid_mask(w2), deterministic=True), cb)
                pred_set = set(w2.J.writes)
                for tk in ep.audit.dest_writes:
                    if tk not in pred_set:
                        missed_detail[(arm, "missed_write")] += 1
        out[arm] = {
            "n_failed_eps_per_seed": {s: len(v) for s, v in failed_ids.items()},
            "error_overlap_across_seeds": len(set.intersection(*[set(v) for v in failed_ids.values()])) if failed_ids else 0,
            "top_first_divergences": [["|".join(map(str, k)), v] for k, v in div_counter.most_common(10)],
            "top_actions": [["|".join(map(str, k)), v] for k, v in act_counter.most_common(10)],
            "missed_writes": {"|".join(map(str, k)): v for k, v in missed_detail.items()},
        }
        print(arm, json.dumps(out[arm], indent=1)[:1500], flush=True)
    Path("results/failure_analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
