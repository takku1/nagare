"""E5 online-capability A-B-A: structures, not fixed content.

Each episode samples FRESH random bindings (like bench MQAR), so slow-weight
memorization of token->output mappings cannot solve the task: the study
phase must be read every episode. Phase structure: A1 = standard order,
B = flipped (value,key) study order, A2 = standard order.
Measures: savings (A2 vs A1 acquisition speed), forgetting of the flipped
skill after A2, and the accessibility split (intact vs no-write eval).
Arms (native dynamics): N5k intact, N5k no-write, GRU.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2_savings import forward_seq_native  # noqa: E402
from bench.run import make  # noqa: E402
from e2_savings import IGNORE  # noqa: E402


def online_episodes(n, T, P, g, flipped=False, alpha=0.1, vocab=1024):
    assert 4 * P <= T, f"need T>=4P, got T={T} P={P}"
    half = vocab // 2
    x = torch.zeros(n, T, dtype=torch.long)
    y = torch.full((n, T), IGNORE, dtype=torch.long)
    for i in range(n):
        keys = torch.randperm(half - 1, generator=g)[:P] + 1
        vals = torch.randint(half, vocab, (P,), generator=g)
        if flipped:
            x[i, 0:2 * P:2] = vals
            x[i, 1:2 * P:2] = keys
        else:
            x[i, 0:2 * P:2] = keys
            x[i, 1:2 * P:2] = vals
        pos = torch.arange(2 * P, T, dtype=torch.float)
        w = (pos - 2 * P + 1) ** (-alpha)
        q = torch.multinomial(w, P, replacement=False, generator=g) + 2 * P
        x[i, q] = keys
        y[i, q] = vals
    return x, y


@torch.no_grad()
def acc_on(model, gen_fn, P, n=256, T=128, seed=0, no_write=False, vocab=1024):
    g = torch.Generator().manual_seed(96_000 + seed)
    x, y = gen_fn(n, T, P, g)
    p = forward_seq_native(model, x, no_write).argmax(-1)
    lab = y != IGNORE
    return float(((p == y) & lab).sum() / lab.sum())


def train(model, gen_fn, P, steps, batch, T, seed, no_write=False, probe_every=25):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(seed)
    model.train()
    curve = []
    for i in range(steps):
        x, y = gen_fn(batch, T, P, g)
        out = forward_seq_native(model, x, no_write) if no_write else model.forward_seq(x)
        loss = nn.functional.cross_entropy(out.reshape(-1, 1024), y.reshape(-1), ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (i + 1) % probe_every == 0:
            model.eval()
            a = acc_on(model, gen_fn, P, T=T, no_write=no_write)
            model.train()
            curve.append([i + 1, round(a, 4)])
    return curve


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--train-len", type=int, default=128)
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--probe-every", type=int, default=25)
    args = ap.parse_args()
    assert 4 * args.pairs <= args.train_len
    torch.set_num_threads(1)
    std = lambda n, T, P, g: online_episodes(n, T, P, g, flipped=False)
    flip = lambda n, T, P, g: online_episodes(n, T, P, g, flipped=True)
    design = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    result = {"scope": "E5 online-capability A-B-A; fresh bindings per episode",
              "design": design}
    for spec, label, no_write in (("N5k:64", "n5k_intact", False),
                                  ("N5k:64", "n5k_nowrite", True),
                                  ("GRU:64", "gru", False)):
        torch.manual_seed(100)
        m = make(spec, 1024, 1024)
        curves = {}
        t0 = time.time()
        for phase, gen, seed in (("A1", std, 1000), ("B", flip, 2000), ("A2", std, 3000)):
            curves[phase] = train(m, gen, args.pairs, args.steps, args.batch,
                                  args.train_len, seed, no_write, args.probe_every)
        m.eval()
        finals = {}
        for mode, nw in (("intact", False), ("nowrite", True)):
            finals[mode] = {"standard": round(acc_on(m, std, args.pairs, no_write=nw), 4),
                            "flipped": round(acc_on(m, flip, args.pairs, no_write=nw), 4)}
        result[label] = {"curves": {k: v[:8] for k, v in curves.items()},
                         "full_curves": curves,
                         "finals": finals, "seconds": round(time.time() - t0, 1)}
        print(label, "A1[25,50]:", curves["A1"][0][1], curves["A1"][1][1],
              "B[25]:", curves["B"][0][1], "A2[25]:", curves["A2"][0][1],
              "finals:", finals, flush=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
