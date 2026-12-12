"""E3 rule flip: standard MQAR order -> value,key order, same pairs.

Phase 1: train on standard order (fixed pair-set). Phase 2: flip study order
to value,key with identical pairs/bindings. Arms: continued model vs fresh
model trained only on flipped order. Tests whether the direction-lock found
in Iteration 2 (stores hold directed transitions; gate accepts k->v) slows
relearning, and whether the gate re-specializes. Eval on flipped (target) and
standard (forgetting) orders.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench.run import make  # noqa: E402
from e2_savings import acc_on, episodes, fixed_sets, forward_seq_native  # noqa: E402

IGNORE = -100


def episodes_swapped(n, T, pairset, g, alpha=0.1):
    keys, vals = pairset
    P = keys.shape[0]
    x = torch.zeros(n, T, dtype=torch.long)
    y = torch.full((n, T), IGNORE, dtype=torch.long)
    ki = torch.randint(0, P, (n, P), generator=g)
    for i in range(n):
        x[i, 0:2 * P:2] = vals[ki[i]]
        x[i, 1:2 * P:2] = keys[ki[i]]
        pos = torch.arange(2 * P, T, dtype=torch.float)
        w = (pos - 2 * P + 1) ** (-alpha)
        q = torch.multinomial(w, P, replacement=False, generator=g) + 2 * P
        x[i, q] = keys[ki[i]]
        y[i, q] = vals[ki[i]]
    return x, y


def train_on(model, gen, pairset, steps, batch, T, seed, no_write=False, probe_every=100):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(seed)
    model.train()
    curve = []
    for i in range(steps):
        x, y = gen(batch, T, pairset, g)
        out = forward_seq_native(model, x, no_write) if no_write else model.forward_seq(x)
        loss = nn.functional.cross_entropy(out.reshape(-1, 1024), y.reshape(-1), ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (i + 1) % probe_every == 0:
            model.eval()
            gx = torch.Generator().manual_seed(95_000 + i)
            xe, ye = gen(256, T, pairset, gx)
            with torch.no_grad():
                p = (forward_seq_native(model, xe, no_write) if no_write
                     else model.forward_seq(xe)).argmax(-1)
            lab = ye != IGNORE
            curve.append([i + 1, round(float(((p == ye) & lab).sum() / lab.sum()), 4)])
            model.train()
    return curve


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--train-len", type=int, default=64)
    ap.add_argument("--probe-every", type=int, default=100)
    ap.add_argument("--prior", choices=("same", "unrelated"), default="same",
                    help="same: standard-A then flipped-A; unrelated: standard-B then flipped-A")
    # NOTE: each train_on call builds a fresh AdamW, so phase 2 always starts
    # with reset optimizer state; no carryover confound by construction.
    args = ap.parse_args()
    torch.set_num_threads(1)
    setA, setB = fixed_sets()
    prior = setA if args.prior == "same" else setB
    result = {"scope": "E3 standard->swapped rule flip; same pairs, flipped order",
              "design": {"steps_per_phase": args.steps, "pairs": 32, "prior": args.prior}}
    # Continued: standard then flipped.
    torch.manual_seed(100)
    m = make("N5k:64", 1024, 1024)
    t0 = time.time()
    c1 = train_on(m, episodes, prior, args.steps, args.batch, args.train_len, 1000,
                  probe_every=args.probe_every)
    c2 = train_on(m, episodes_swapped, setA, args.steps, args.batch, args.train_len, 2000,
                  probe_every=args.probe_every)
    m.eval()
    ge = torch.Generator().manual_seed(96_000)
    xe, ye = episodes_swapped(256, args.train_len, setA, ge)
    with torch.no_grad():
        p = m.forward_seq(xe).argmax(-1)
    lab = ye != IGNORE
    result["n5k_continued"] = {"curves": {"standard": c1, "flipped": c2},
                               "final_acc_flipped": round(float(((p == ye) & lab).sum() / lab.sum()), 4),
                               "seconds": round(time.time() - t0, 1)}
    # Fresh: flipped only.
    torch.manual_seed(100)
    m2 = make("N5k:64", 1024, 1024)
    t0 = time.time()
    c3 = train_on(m2, episodes_swapped, setA, args.steps, args.batch, args.train_len, 2000,
                  probe_every=args.probe_every)
    m2.eval()
    result["n5k_fresh"] = {"curves": {"flipped": c3}, "seconds": round(time.time() - t0, 1)}
    print("continued flipped[100,200]:", c2[0][1], c2[1][1],
          "fresh flipped[100,200]:", c3[0][1], c3[1][1], flush=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
