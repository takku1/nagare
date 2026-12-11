"""Head-to-head: LDGN trace policy vs plain baselines on IDENTICAL episodes.

Tasks (frozen v1):
  tcc1        TCC-1 episodes (P=8, value-or-EMPTY target, 17 classes)
  tcc2        TCC-2 episodes (P in 8/13/19)
  recall_mqar Token WRITE/QUERY programs (8 pairs, 4 keys = machine codebook limit)
  recall_rep  Token WRITE/QUERY programs (16 pairs, 4 keys, repetitions)
  recall_del  Token WRITE + 64 distractors + QUERY
LDGN trains trace-supervised on Token episodes; baselines train on converted
integer sequences of the SAME episode pool (iso-data: identical multisets).
Shared scoring: TCC tasks use balanced accuracy (EMPTY recall + nonempty
exact-value mean); recall tasks use exact-value accuracy.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

POOL = 2048
EVAL_N = 1024


def job(cfg) -> dict:
    from ldgn.bench.env import configure_threads
    configure_threads()
    torch.set_num_threads(1)
    import torch.nn as nn
    from ldgn.bench.seq_baselines import BASELINES as BL, Budget, param_count
    from ldgn.bench.tcc_convert import (build_recall_episodes, recall_oracle_action,
                                        recall_to_ids, tcc_episodes_to_matrix)
    from ldgn.bench.env import configure_threads as _ct_head2head
    _ct_head2head()
    from ldgn.bench.tiers import TIERS, tier_lengths
    from ldgn.catalog import valid_mask
    from ldgn.diagnostics import evaluate_policy
    from ldgn.executor import begin_token, create_context, step
    from ldgn.memory import Codebook
    from ldgn.orchestrator import InstructionPolicy, extract_features
    from ldgn.tasks import generate_tcc012_batch
    from ldgn.traces import oracle_action_for_context
    from ldgn.types import DEFAULT_B, DEFAULT_D, DEFAULT_S, TOKEN_TYPE_TO_ID

    task_id, arm, seed, tag = cfg
    tier = TIERS[tag]
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed * 7919 + 13)
    EVAL_N = tier.eval_n
    UPDATES = tier.updates

    if task_id in ("tcc1", "tcc2"):
        tcc_task = "TCC-1" if task_id == "tcc1" else "TCC-2"
        pool, _ = generate_tcc012_batch(tcc_task, 64, POOL, int(rng.integers(0, 2**31)))
        oracle, oracle_name = oracle_action_for_context, tcc_task
        n_classes = 17
        def to_xy(eps):
            return tcc_episodes_to_matrix(eps)
        vocab = 19  # codec ids max out at residue 18
    else:
        # Distinct task specs (a previous version passed n_pairs=8 to both,
        # making recall_mqar and recall_rep token-identical duplicates).
        mode, n_pairs, kw = {
            "recall_mqar": ("mqar", 8, {"n_keys": 4}),
            "recall_rep": ("repeated_key", 16, {}),
            "recall_del": ("delayed_recall", 8, {"delay": 64}),
        }[task_id]
        pool = build_recall_episodes(n_pairs, POOL,
                                     int(rng.integers(0, 2**31)), mode=mode, **kw)
        oracle, oracle_name = recall_oracle_action, "RECALL"
        n_classes = 16
        def to_xy(eps):
            seqs = [recall_to_ids(ep) for ep in eps]
            L = max(len(s) for s in seqs)
            x = np.zeros((len(seqs), L), dtype=np.int64)
            for i, s in enumerate(seqs):
                x[i, : len(s)] = s
            return x, np.asarray([ep.target for ep in eps], dtype=np.int64)
        vocab = 32

    if arm == "ldgn":
        torch.manual_seed(seed)
        codebook = Codebook.create(D=DEFAULT_D, seed=42)
        policy = InstructionPolicy(arm="state_conditioned")
        opt = torch.optim.AdamW(policy.parameters(), lr=0.003, weight_decay=0.01)
        losses = []
        for upd in range(UPDATES):
            eps = [pool[(upd * 32 + j) % POOL] for j in range(32)]
            tt_l, ft_l, mk_l, ac_l = [], [], [], []
            for ep in eps:
                w = create_context()
                tb = "TCC-4" if ep.task.startswith("TCC-4") else ep.task
                for idx, tok in enumerate(ep.tokens):
                    begin_token(w, tok, idx)
                    while not w.terminal:
                        mk_l.append(valid_mask(w))
                        ac_l.append(oracle(w, oracle_name if oracle_name == "RECALL" else tb))
                        tt_l.append(TOKEN_TYPE_TO_ID[w.x.token_type])
                        ft_l.append(extract_features(w, "state_conditioned"))
                        step(w, ac_l[-1], codebook)
            tt = torch.tensor(tt_l, dtype=torch.long)
            ft = torch.from_numpy(np.stack(ft_l, axis=0))
            mk = torch.from_numpy(np.stack(mk_l, axis=0))
            ac = torch.tensor(ac_l, dtype=torch.long)
            opt.zero_grad()
            lp = policy(tt, ft, mk)
            loss = -lp.gather(1, ac.unsqueeze(1)).squeeze(1).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        out = {"arm": arm, "params": policy.param_count(), "loss_end": losses[-1],
               "loss_curve": [losses[i] for i in range(0, len(losses), max(1, len(losses) // 20))]}
        eval_fn = lambda eps: evaluate_policy(policy, eps, codebook, D=DEFAULT_D).balanced_accuracy
        eval_eps_fn = lambda L: (generate_tcc012_batch(tcc_task, L, EVAL_N, 91000 + L)[0]
                                 if task_id in ("tcc1", "tcc2")
                                 else build_recall_episodes(n_pairs,
                                                            EVAL_N, 91000 + L, mode=mode, **kw))
    else:
        torch.manual_seed(seed)
        ref = param_count(BL["gru"](vocab, n_classes, hidden=64))
        if arm == "gru":
            model = BL["gru"](vocab, n_classes, hidden=64)
        elif arm in ("lstm", "ssm", "gla"):
            from ldgn.bench.seq_baselines import iso_param_config
            h = iso_param_config(vocab, n_classes, arm, ref)["hidden"]
            model = BL[arm](vocab, n_classes, hidden=h)
        else:
            from ldgn.bench.seq_baselines import iso_param_config
            from ldgn.bench.tiers import tier_lengths as _tl
            if task_id in ("tcc1", "tcc2"):
                max_L = _tl([64, 128, 256, 512], tier.n_lengths)[-1] * 3  # codec expands tokens ~3x
            else:
                # exact worst-case id length: writes*3 + query*2
                max_L = {"recall_mqar": 8 * 3 + 2, "recall_rep": 16 * 3 + 2,
                         "recall_del": 3 + 64 * 3 + 2}[task_id]
            c = iso_param_config(vocab, n_classes, "transformer", ref, max_len=max_L)
            model = BL["transformer"](vocab, n_classes, d_model=c["d_model"], nhead=c["nhead"],
                                      layers=c["layers"], ff_mult=c["ff_mult"], max_len=c["max_len"])
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        blosses = []
        for upd in range(UPDATES):
            eps = [pool[(upd * 32 + j) % POOL] for j in range(32)]
            xb, yb = to_xy(eps)
            xt = torch.from_numpy(xb)
            if int(xt.max()) >= vocab:
                raise AssertionError(f"vocab overflow {int(xt.max())} >= {vocab}")
            yt = torch.from_numpy(yb)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(xt), yt)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            blosses.append(float(loss.item()))
        out = {"arm": arm, "params": param_count(model), "loss_end": float(loss.item()),
               "loss_curve": [blosses[i] for i in range(0, len(blosses), max(1, len(blosses) // 20))]}

        def eval_fn(eps):
            xb, yb = to_xy(eps)
            with torch.no_grad():
                # minibatch the forward: identical math, bounded memory
                # (a single 1024-ep GLA forward is the slowest op in the suite)
                preds = []
                for s in range(0, xb.shape[0], 64):
                    preds.append(model(torch.from_numpy(xb[s:s + 64])).argmax(dim=-1))
                pred = torch.cat(preds, dim=0).numpy()
            if task_id in ("tcc1", "tcc2"):
                e_mask = yb == 16
                e_rec = float((pred[e_mask] == 16).mean()) if e_mask.any() else 0.0
                n_rec = float((pred[~e_mask] == yb[~e_mask]).mean()) if (~e_mask).any() else 0.0
                return 0.5 * (e_rec + n_rec)
            return float((pred == yb).mean())

        def eval_eps_fn(L):
            if task_id in ("tcc1", "tcc2"):
                return generate_tcc012_batch(tcc_task, L, EVAL_N, 91000 + L)[0]
            return build_recall_episodes(n_pairs,
                                         EVAL_N, 91000 + L, mode=mode, **kw)

    row = {}
    all_L = [64, 128, 256, 512] if task_id in ("tcc1", "tcc2") else [0]
    for L in tier_lengths(all_L, tier.n_lengths):
        eps = eval_eps_fn(L) if L else eval_eps_fn(0)
        row[str(L)] = round(float(eval_fn(eps)), 4)
    out.update({"task": task_id, "seed": seed, "eval": row,
                "elapsed": round(time.perf_counter() - t0)})
    print(f"done {task_id} {arm} seed={seed} {row} ({out['elapsed']}s)", flush=True)
    return out


ARM_COST = {"ldgn": 0, "transformer": 1, "gla": 2, "ssm": 3, "lstm": 4, "gru": 5}


def job_path(tag: str, task: str, arm: str, seed: int) -> Path:
    d = Path("results/h2h_jobs")
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{tag}_{task}_{arm}_seed{seed}.json"


def main() -> None:
    import sys
    from ldgn.bench.env import configure_threads
    from ldgn.bench.tiers import TIERS, tier_lengths

    configure_threads()
    tag = sys.argv[1] if len(sys.argv) > 1 else "screening"
    tier = TIERS[tag]
    import os
    tasks = ("tcc1", "tcc2", "recall_mqar", "recall_rep", "recall_del")
    arms = ("ldgn", "gru", "lstm", "transformer", "ssm", "gla")
    if os.environ.get("TASK_ONLY"):
        tasks = tuple(t for t in tasks if t in os.environ["TASK_ONLY"].split(","))
    if os.environ.get("ARM_ONLY"):
        arms = tuple(a for a in arms if a in os.environ["ARM_ONLY"].split(","))
    jobs = []
    for t in tasks:
        for a in arms:
            for s in tier.seeds:
                if job_path(tag, t, a, s).exists():
                    continue  # resume: skip finished jobs
                jobs.append((t, a, s, tag))
    # expensive-first scheduling keeps the tail short
    jobs.sort(key=lambda j: (ARM_COST[j[1]], j[0], j[2]))
    print(f"tier={tag} jobs={len(jobs)} (skipped finished)", flush=True)
    out: list = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
        for f in as_completed([ex.submit(job, j) for j in jobs]):
            r = f.result()
            job_path(tag, r["task"], r["arm"], r["seed"]).write_text(
                json.dumps(r, indent=1), encoding="utf-8")
            out.append(r)
    # aggregate from per-job files (robust to interruption)
    out = [json.loads(p.read_text(encoding="utf-8")) for p in Path("results/h2h_jobs").glob(f"{tag}_*.json")]
    out.sort(key=lambda r: (r["task"], r["arm"], r["seed"]))
    Path(f"results/head2head_{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    agg: dict = {}
    for r in out:
        for L, v in r["eval"].items():
            agg.setdefault((r["task"], r["arm"], L), []).append(v)
    for k in sorted(agg):
        print(k, f"mean={np.mean(agg[k]):.4f} min={np.min(agg[k]):.4f}")


if __name__ == "__main__":
    main()
