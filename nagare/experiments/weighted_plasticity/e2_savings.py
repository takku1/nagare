"""E2 savings test: A-B-A blocks on fixed disjoint MQAR pair-sets.

Two fixed pair-sets (A, B: 16 pairs each, disjoint keys and values) alternate
as the training distribution: A1 (800 steps) -> B (800) -> A2 (800). Same
structure, disjoint content. Only slow weights persist across phases (the
fast store re-inits per episode), so this tests slow-weight preservation and
re-acquisition speed. Savings = accuracy-on-A early in A2 minus early in A1
(positive = reuse, negative = interference). B-accuracy after A2 measures
forgetting. Arms (each evaluated in its native dynamics): N5k intact, N5k
no-write (slow-weights-only recurrent control), GRU control.
Eval uses resampled query placements from the fixed sets.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.run import make  # noqa: E402

IGNORE = -100


def fixed_sets(seed=0, P=32, vocab=1024):
    g = torch.Generator().manual_seed(seed)
    half = vocab // 2
    keys = torch.randperm(half - 1, generator=g)[: 2 * P].reshape(2, P) + 1
    # Values sampled WITHOUT replacement across both sets: disjoint value
    # populations, as documented (2026-12-12 audit found randint overlap).
    vals = (torch.randperm(half, generator=g)[: 2 * P] + half).reshape(2, P)
    return (keys[0], vals[0]), (keys[1], vals[1])


def episodes(n, T, pairset, g, alpha=0.1):
    keys, vals = pairset
    P = keys.shape[0]
    x = torch.zeros(n, T, dtype=torch.long)
    y = torch.full((n, T), IGNORE, dtype=torch.long)
    ki = torch.randint(0, P, (n, P), generator=g)
    for i in range(n):
        x[i, 0:2 * P:2] = keys[ki[i]]
        x[i, 1:2 * P:2] = vals[ki[i]]
        pos = torch.arange(2 * P, T, dtype=torch.float)
        w = (pos - 2 * P + 1) ** (-alpha)
        q = torch.multinomial(w, P, replacement=False, generator=g) + 2 * P
        x[i, q] = keys[ki[i]]
        y[i, q] = vals[ki[i]]
    return x, y


def forward_seq_native(model, x, no_write):
    if not no_write or not hasattr(model, "init_state"):
        return model.forward_seq(x)
    state = model.init_state(x.shape[0])
    outs = []
    for t in range(x.shape[1]):
        state = model.step(state, model.E[x[:, t]], write=False)
        outs.append(model.out(state[0]))
    return torch.stack(outs, 1)


@torch.no_grad()
def acc_on(model, pairset, n=256, T=128, seed=0, no_write=False):
    g = torch.Generator().manual_seed(90_000 + seed)
    x, y = episodes(n, T, pairset, g)
    p = forward_seq_native(model, x, no_write).argmax(-1)
    lab = y != IGNORE
    return float(((p == y) & lab).sum() / lab.sum())


def train(model, pairset, steps, batch, T, seed, no_write=False, probe_every=100):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(seed)
    model.train()
    curve = []
    for i in range(steps):
        x, y = episodes(batch, T, pairset, g)
        out = forward_seq_native(model, x, no_write) if no_write else model.forward_seq(x)
        loss = nn.functional.cross_entropy(out.reshape(-1, 1024), y.reshape(-1), ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (i + 1) % probe_every == 0:
            model.eval()
            a = acc_on(model, pairset, T=T, no_write=no_write)
            model.train()
            curve.append([i + 1, round(a, 4)])
    return curve


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--train-len", type=int, default=128)
    ap.add_argument("--probe-every", type=int, default=100)
    ap.add_argument("--a2-nowrite", action="store_true",
                    help="consolidation probe: relearn A in phase A2 with writes disabled")
    ap.add_argument("--arms", default="all",
                    help="comma list among intact,nowrite,gru; default all (use intact for the consolidation probe)")
    args = ap.parse_args()
    torch.set_num_threads(1)
    setA, setB = fixed_sets()
    assert 4 * 32 <= args.train_len, "need train_len>=128 for 32 pairs (no query room)"
    result = {"scope": "E2 A-B-A savings; fixed disjoint pair-sets, native-dynamics eval",
              "design": {**vars(args), "vocab": 1024}}
    want = set(args.arms.split(",")) if args.arms != "all" else None
    for spec, label, no_write in (("N5k:64", "n5k_intact", False),
                                  ("N5k:64", "n5k_nowrite", True),
                                  ("GRU:64", "gru", False)):
        if want is not None and label not in want:
            continue
        torch.manual_seed(100)
        m = make(spec, 1024, 1024)
        curves = {}
        t0 = time.time()
        for phase, ps, seed in (("A1", setA, 1000), ("B", setB, 2000), ("A2", setA, 3000)):
            nw = no_write or (args.a2_nowrite and phase == "A2")
            curves[phase] = train(m, ps, args.steps, args.batch, args.train_len, seed, nw,
                                  args.probe_every)
        m.eval()
        result[label] = {"curves": curves, "seconds": round(time.time() - t0, 1),
                         "final_acc_A": round(acc_on(m, setA, T=args.train_len, no_write=no_write), 4),
                         "final_acc_B": round(acc_on(m, setB, T=args.train_len, no_write=no_write), 4)}
        print(label, "A1[100,200]:", curves["A1"][0][1], curves["A1"][1][1],
              "A2[100,200]:", curves["A2"][0][1], curves["A2"][1][1],
              "finalA:", result[label]["final_acc_A"],
              "finalB:", result[label]["final_acc_B"], flush=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
