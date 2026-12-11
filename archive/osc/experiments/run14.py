"""Rev14 trainer / evaluator shared by development and preregistered runs.

  py experiments/run14.py dev  --kinds GX14,GRU --tasks bg4 --seeds 100,101 [--steps 1000] [--lr 3e-3] [--out name]
  rows -> results/<out>.jsonl  (one JSON row per (task, kind, seed, lr); resumable)

Selection rule (§19): validation set (data seed 5000+seed) picks LR and checkpoint; the reported
number is on the evaluation set (data seed 9000+seed). Checkpoints are evaluated every `ckpt` steps.
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
from osc import baselines14 as BL, tasks14 as T  # noqa: E402

SIZES = {}


def size_of(kind):
    if kind not in SIZES:
        SIZES[kind] = BL.matched_size(kind, T.VOCAB, T.OUT)
    return SIZES[kind]


def acc(m, x, y, **kw):
    with torch.no_grad():
        return float((m(x, **kw).argmax(-1) == y).float().mean())


def pair_correct(m, P, g, n):
    x, y, x2, y2, _ = T.binding_graded(n, P, g, twins=True)
    with torch.no_grad():
        a = m(x).argmax(-1) == y
        b = m(x2).argmax(-1) == y2
    return float((a & b).float().mean())


def train_eval(task, kind, seed, steps=1000, lr=3e-3, batch=64, clip=1.0, ckpt=100, eval_n=1000,
               interventions=True, over=None):
    torch.manual_seed(seed)
    size, n_par = size_of(kind)
    m = BL.build(kind, T.VOCAB, T.OUT, size, **(over or {}))
    n_par = BL.n_params(m)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    g = torch.Generator().manual_seed(1000 + seed)
    xv, yv, _ = T.TASKS[task](eval_n, torch.Generator().manual_seed(5000 + seed))
    best, best_state, best_step, curve, diverged = -1.0, None, 0, [], False
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        x, y, _ = T.TASKS[task](batch, g)
        loss = Fn.cross_entropy(m(x), y)
        if not torch.isfinite(loss):
            diverged = True
            break
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), clip); opt.step()
        if step % ckpt == 0 or step == steps:
            va = acc(m, xv, yv)
            curve.append(round(va, 3))
            if va > best:
                best, best_state, best_step = va, copy.deepcopy(m.state_dict()), step
    train_s = time.perf_counter() - t0
    if best_state is not None:
        m.load_state_dict(best_state)
    ge = torch.Generator().manual_seed(9000 + seed)
    x, y, at = T.TASKS[task](eval_n, ge)
    row = {"task": task, "model": kind, "seed": seed, "lr": lr, "steps": steps, "params": n_par, "size": size,
           "val_best": best, "best_step": best_step, "val_curve": curve, "train_s": round(train_s, 1),
           "diverged": diverged, "acc": acc(m, x, y)}
    if task.startswith("bg") and task[2:].isdigit():
        row["pair_correct"] = pair_correct(m, int(task[2:]), torch.Generator().manual_seed(9500 + seed), eval_n)
    if hasattr(m, "stats"):
        with torch.no_grad():
            m(x[:200])
        row.update({k: round(v, 4) for k, v in m.stats.items()})
    if interventions and kind.startswith(("GX", "EU", "EX")):
        torch.manual_seed(77 + seed)
        for iv in ("phase", "amplitude"):
            row[f"acc_{iv}"] = acc(m, x, y, intervene=iv, at=x.shape[1] - 1)        # just before readout
            row[f"acc_{iv}_mid"] = acc(m, x, y, intervene=iv, at=at)
    return row


def run_rows(out, kinds, tasks, seeds, lrs, steps, over=None):
    p = ROOT / "results" / f"{out}.jsonl"
    have = set()
    if p.exists():
        have = {(r["task"], r["model"], r["seed"], r["lr"]) for r in map(json.loads, filter(str.strip, p.read_text().splitlines()))}
    with p.open("a") as f:
        for task in tasks:
            for kind in kinds:
                for seed in seeds:
                    for lr in lrs:
                        if (task, kind, seed, lr) in have:
                            continue
                        r = train_eval(task, kind, seed, steps=steps, lr=lr, over=over)
                        f.write(json.dumps(r) + "\n"); f.flush()
                        extra = f" pc={r['pair_correct']:.3f}" if "pair_correct" in r else ""
                        print(seed, task, kind, lr, f"acc={r['acc']:.3f}{extra}", f"{r['train_s']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev"])
    ap.add_argument("--kinds"); ap.add_argument("--tasks"); ap.add_argument("--seeds")
    ap.add_argument("--lrs", default="0.003"); ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--out", default="dev14"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--over", default="{}")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    run_rows(a.out, a.kinds.split(","), a.tasks.split(","), [int(s) for s in a.seeds.split(",")],
             [float(v) for v in a.lrs.split(",")], a.steps, json.loads(a.over))
