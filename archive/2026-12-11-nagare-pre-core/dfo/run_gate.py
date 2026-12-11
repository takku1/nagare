"""D0-S learnability gate and first diagnostic task (spec §03.1, §04) on development seeds. [DEV] only.

py dfo/run_gate.py --arm D0 --binding two_token --seed 100 [--updates 1500]
Writes one jsonl row per (seed, probe, P, D) to results/dfo_gate.jsonl. Eval episodes come from the eval RNG stream,
which is disjoint from the training stream (tasks.stream).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfo import tasks as T  # noqa: E402
from dfo.graph import random_graph  # noqa: E402
from dfo.model import DFO, answer_loss  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "dfo_gate.jsonl"


def tens(b):
    return torch.as_tensor(b.u), torch.as_tensor(b.mask), torch.as_tensor(b.y)


@torch.no_grad()
def evaluate(m, seed, P, D, n, binding, queries=2, filler="distractor"):
    rng = T.stream("eval", seed * 1000 + P * 100 + D + (7 if queries == 1 else 0))
    hit1 = hit2 = stale = other = 0
    done = 0
    while done < n:
        k = min(250, n - done)
        b = T.selection_batch(rng, k, Ps=(P,), Ds=(D,), queries=queries, filler=filler, binding=binding)
        u, mk, y = tens(b)
        pred = m(u, mk).argmax(-1)
        for i in range(k):
            ans = np.nonzero(b.y[i] >= 0)[0]
            p = pred[i, ans].numpy()
            meta = b.meta[i]
            hit1 += int(p[0] == b.y[i, ans[0]])
            if queries == 2:
                hit2 += int(p[1] == b.y[i, ans[1]])
                stale += int(p[1] == b.y[i, ans[0]])
                other += int(p[1] in meta["vals"] and p[1] not in (b.y[i, ans[0]], b.y[i, ans[1]]))
        done += k
    r = dict(first=hit1 / n)
    if queries == 2:
        r.update(second=hit2 / n, stale=stale / n, other_stored=other / n)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="D0")
    ap.add_argument("--binding", default="two_token")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n_eval", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    m = DFO(a.arm, random_graph())
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    rng = T.stream("train", a.seed)
    t0 = time.time()
    first = last = None
    gn_log = []
    for step in range(a.updates):
        u, mk, y = tens(T.selection_batch(rng, a.batch, binding=a.binding))
        loss = answer_loss(m(u, mk), y)
        opt.zero_grad(); loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
        if not np.isfinite(loss.item()) or not np.isfinite(gn):
            raise SystemExit(f"nonfinite at step {step}")       # abort, no silent retry
        opt.step()
        first = loss.item() if first is None else first
        last = loss.item()
        gn_log.append(gn)
        if step % 250 == 0:
            print(f"{a.arm} {a.binding} s{a.seed} step {step} loss {last:.3f} gn {gn:.2f} {time.time()-t0:.0f}s", flush=True)
    base = dict(arm=a.arm, binding=a.binding, seed=a.seed, updates=a.updates, graph=m.graph.sha256[:16])
    rows = [dict(base, probe="train", loss_first=first, loss_last=last, gn_median=float(np.median(gn_log)),
                 clip_frac=float(np.mean(np.array(gn_log) > 1)), sec=time.time() - t0)]
    m.eval()
    for P in (2, 4):                                            # learnability gate: single query, D = 0
        rows.append(dict(base, probe="gate", P=P, D=0, **evaluate(m, a.seed, P, 0, a.n_eval, a.binding, queries=1)))
    for P in (2, 3, 4):
        for D in (0, 4, 8, 16):
            rows.append(dict(base, probe="select", P=P, D=D, **evaluate(m, a.seed, P, D, a.n_eval, a.binding)))
    with OUT.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(rows[:3]), flush=True)


if __name__ == "__main__":
    main()
