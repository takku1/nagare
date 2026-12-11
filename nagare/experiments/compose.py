"""Composition on the core: retrieve -> hold -> transform -> recommit -> transform (theory §8.5). [DEV] seeds 100-102.

Task bindperm2g: pairs, QUERY, key, 4 NULL, op_a, 4 NULL, op_b -> b(a(v)); held-out = unseen (a, b) pairs.
The intermediate a(v) is never stored and must survive 4 input-free steps before op_b acts on it.
Arms (rdm/core.py): N0 (no now-key), N1 (gated), N1u (read always on). Learned gates are taught by oracle fading:
    teacher "q"   window after the QUERY only (what every earlier run used)
    teacher "qa"  windows after the QUERY and after op_a (tells the gate *when to recommit*)
The teacher fades to zero by 60% of training; evaluation has no oracle. Errors are classified by rdm.tasks.compose_errors:
stale_intermediate = stopped after op_a; skipped_first = op_b applied to the original value, not the intermediate.

    py experiments/compose.py 100 [steps] [arm:teacher,...]   -> results/compose(_ck).jsonl, results/ckpt/compose/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdm.core import build_core  # noqa: E402
from rdm.tasks import OP0, OUT, QUERY, SUITE, VOCAB, compose_errors  # noqa: E402

CONFIGS = [("N0", "none"), ("N1", "q"), ("N1", "qa"), ("N1u", "q"), ("N1u", "qa")]


def teacher(x, k, after_op):
    """(B, T) window: k steps from 2 after each QUERY, and (after_op) from 1 after the first of the last two ops."""
    B, T = x.shape
    t = torch.arange(T)[None]
    w = torch.zeros(B, T)
    pq = (x == QUERY).float().argmax(1, keepdim=True)
    w = torch.maximum(w, ((t >= pq + 2) & (t < pq + 2 + k)).float())
    if after_op:
        isop = (x >= OP0) & (x < OP0 + 4)
        pa = torch.where(isop, t.expand_as(x), -1).topk(2, 1).values[:, 1:2]
        w = torch.maximum(w, ((t >= pa + 1) & (t < pa + 1 + k)).float())
    return w


def train(m, steps, seed, mode, lr=3e-3, batch=64, ramp=0.6, task="bindperm2g"):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    fn = SUITE[task][0]
    losses = []
    for i in range(steps):
        x, y, _ = fn(batch, g)
        hook = None
        if mode != "none":
            m.now_fade = min(1.0, i / (ramp * steps))
            w = teacher(x, m.tag_k, mode == "qa")
            T = x.shape[1]
            hook = lambda t, st, w=w, T=T: (st, {"rel": w[:, t] if t < T else torch.zeros(w.shape[0])})
        loss = torch.nn.functional.cross_entropy(m(x, hook=hook), y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    m.now_fade = None
    return sum(losses[:50]) / 50, sum(losses[-50:]) / 50


def evaluate(m, seed, n=1000):
    m.eval(); m.now_fade = None
    rows = []
    for task in ("bindperm2g", "bindpermg"):
        for held in (False, True):
            x, y, _ = SUITE[task][int(held)](n, torch.Generator().manual_seed(66_000 + seed + 10 * held))
            with torch.no_grad():
                p = m(x).argmax(1)
            rows.append(dict(probe="compose", task=task, held_out=held, **compose_errors(x, p)))
    return rows


def main():
    s = int(sys.argv[1])
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2500
    configs = [tuple(c.split(":")) for c in sys.argv[3].split(",")] if len(sys.argv) > 3 else CONFIGS
    out = ROOT / "results" / ("compose.jsonl" if len(sys.argv) <= 3 else "compose_ck.jsonl")
    ck = ROOT / "results" / "ckpt" / "compose"; ck.mkdir(parents=True, exist_ok=True)
    for cfg in configs:
        arm, mode, task = (cfg + ("bindperm2g",))[:3]
        t0 = time.time()
        m = build_core(arm, VOCAB, OUT, 64)
        lf, ll = train(m, steps, s, mode, task=task)
        torch.save(m.state_dict(), ck / f"{arm}_{mode}_{task}_{steps}_{s}.pt")
        rows = evaluate(m, s)
        with out.open("a") as f:
            for r in rows:
                f.write(json.dumps(dict(arm=arm, teacher=mode, train_task=task, seed=s, steps=steps, loss_first=lf, loss_last=ll, **r)) + "\n")
        txt = " | ".join(f"{r['task'][-3:]}{'H' if r['held_out'] else 'I'} {r['correct']:.2f} "
                         f"(int {r['stale_intermediate']:.2f} skip {r['skipped_first']:.2f})" for r in rows)
        print(f"{arm:4s} {mode:4s} {task} s{s} {txt}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
