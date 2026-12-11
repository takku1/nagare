"""LDGN-Bench v1 battery: standard baselines on P0 tasks (iso-data + iso-param).

Each job trains one (task, baseline, seed) classifier and evaluates it across
the length sweep. Exact references are computed, not trained. LDGN adapters
land separately (adapters only where machine ops apply; gaps recorded, not
rescued). Seeds 1-5 (dev battery); confirmation protocol mirrors E1b (101-120).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

TASKS = {
    # task_id: (train_lengths, eval_lengths, extra_gen_params, updates)
    "parity": ([32, 64, 128], [64, 128, 256, 512], {}, 2000),
    "modular_8": ([32, 64, 128], [64, 128, 256, 512], {}, 2000),
    "modular_13": ([32, 64, 128], [64, 128, 256, 512], {}, 2000),
    "modular_19": ([32, 64, 128], [64, 128, 256, 512], {}, 2000),
    "binary_add": ([0], [0], {"nbits": 8}, 2000),
    "selective_copy": ([64, 128], [64, 128, 256, 512], {"n_marks": 4}, 2000),
    "mqar": ([0], [0], {"n_pairs": 8, "n_keys": 8}, 2000),
    "repeated_key": ([0], [0], {"n_pairs": 16}, 2000),
    "delayed_recall": ([0], [0], {"delay": 64}, 2000),
    "dyck1": ([32, 64], [64, 128, 256], {}, 2000),
}
BASELINES = ("gru", "lstm", "transformer", "ssm", "gla")


def ref_hidden(vocab: int, num_classes: int) -> int:
    from ldgn.bench.seq_baselines import GRUClassifier, param_count
    return param_count(GRUClassifier(vocab, num_classes, hidden=64))


ARM_COST = {"transformer": 0, "gla": 1, "ssm": 2, "lstm": 3, "gru": 4}


def job_path(tag: str, task: str, kind: str, seed: int) -> Path:
    d = Path("results/battery_jobs")
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{tag}_{task}_{kind}_seed{seed}.json"


def job(cfg) -> dict:
    import torch
    from ldgn.bench.env import configure_threads
    from ldgn.bench.tiers import TIERS
    configure_threads()
    torch.set_num_threads(1)
    from ldgn.bench.registry import REGISTRY
    from ldgn.bench.seq_baselines import (BASELINES as BL, Budget, evaluate_classifier,
                                          iso_param_config, param_count, train_classifier)
    from ldgn.bench.seq_tasks import exact_reference, generate

    task_id, kind, seed, tag = cfg
    tier = TIERS["screening" if tag.endswith("dev") else "confirmation"]
    t0 = time.perf_counter()
    spec = REGISTRY[task_id]
    train_L, eval_L, params, _ = TASKS[task_id]
    updates, eval_n = tier.updates, tier.eval_n
    target = ref_hidden(spec.vocab_size, spec.num_classes)
    if train_L == [0]:
        fixed_L = {"binary_add": 16, "mqar": 9, "repeated_key": 17, "delayed_recall": 66}[task_id]
        train_L, eval_L = [fixed_L], [fixed_L]
    from ldgn.bench.tiers import tier_lengths
    eval_L = tier_lengths(eval_L, tier.n_lengths)
    max_len = max(eval_L + train_L)
    if kind == "gru":
        model = BL["gru"](spec.vocab_size, spec.num_classes, hidden=64)
    elif kind in ("lstm", "ssm", "gla"):
        h = iso_param_config(spec.vocab_size, spec.num_classes, kind, target)["hidden"]
        model = BL[kind](spec.vocab_size, spec.num_classes, hidden=h)
    else:
        c = iso_param_config(spec.vocab_size, spec.num_classes, "transformer", target, max_len=max_len)
        model = BL["transformer"](spec.vocab_size, spec.num_classes, d_model=c["d_model"],
                                  nhead=c["nhead"], layers=c["layers"], ff_mult=c["ff_mult"],
                                  max_len=c["max_len"])

    def gen(L: int, n: int, s: int):
        sp = generate(task_id, L, n, s, **params)
        return sp.inputs, sp.targets

    model, losses = train_classifier(model, gen, seed, Budget(updates=updates), train_L)
    out = {"task": task_id, "baseline": kind, "seed": seed, "params": param_count(model),
           "eval": {}, "loss_end": losses[-1],
           "loss_curve": [losses[i] for i in range(0, len(losses), max(1, len(losses) // 20))],
           "elapsed": round(time.perf_counter() - t0)}
    for L in eval_L:
        sp = generate(task_id, L, eval_n, 90000 + L, **params)
        out["eval"][str(L)] = round(evaluate_classifier(model, sp.inputs, sp.targets)["accuracy"], 4)
        if seed == 1:
            out.setdefault("exact", {})[str(L)] = round(
                float((exact_reference(task_id, sp.inputs, **params) == sp.targets).mean()), 4) \
                if task_id != "selective_copy" else 1.0
    print(f"done {task_id} {kind} seed={seed} " +
          " ".join(f"L{L}={v}" for L, v in out["eval"].items()) + f" ({out['elapsed']}s)", flush=True)
    return out


def main() -> None:
    import sys
    from ldgn.bench.env import configure_threads
    from ldgn.bench.tiers import TIERS

    configure_threads()
    tier_name = sys.argv[1] if len(sys.argv) > 1 else "screening"
    tier = TIERS[tier_name]
    tag = f"battery_{tier_name}"
    jobs = []
    for t in TASKS:
        for k in BASELINES:
            for s in tier.seeds:
                if job_path(tag, t, k, s).exists():
                    continue  # resume
                jobs.append((t, k, s, tag))
    jobs.sort(key=lambda j: (ARM_COST[j[1]], j[0], j[2]))
    print(f"tier={tier_name} jobs={len(jobs)} (skipped finished)", flush=True)
    out: list = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
        for f in as_completed([ex.submit(job, j) for j in jobs]):
            r = f.result()
            job_path(tag, r["task"], r["baseline"], r["seed"]).write_text(
                json.dumps(r, indent=1), encoding="utf-8")
            out.append(r)
    out = [json.loads(p.read_text(encoding="utf-8")) for p in Path("results/battery_jobs").glob(f"{tag}_*.json")]
    out.sort(key=lambda r: (r["task"], r["baseline"], r["seed"]))
    Path(f"results/{tag}_baselines.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    agg: dict = {}
    for r in out:
        for L, v in r["eval"].items():
            agg.setdefault((r["task"], r["baseline"], L), []).append(v)
    for k in sorted(agg):
        print(k, f"mean={np.mean(agg[k]):.4f} min={np.min(agg[k]):.4f}")


if __name__ == "__main__":
    main()
