"""Memorization probe: does the fixed-pair model read the study phase?

Train N5k:64 briefly on fixed 16-pair MQAR, then evaluate three ways:
  normal     resampled query positions, true bindings in study
  scrambled  study pairs randomly rebound (keys paired to wrong values);
             queries still ask the TRUE bindings.
If scrambled accuracy ~= normal, the model ignores the study phase and has
memorized token->output mappings in slow weights. If it collapses, the
study phase is causally used.
Also reports key/value-set overlap of fixed_sets (with-replacement audit).
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2_savings import acc_on, episodes, fixed_sets, forward_seq_native  # noqa: E402
from bench.run import make  # noqa: E402
from e2_savings import IGNORE  # noqa: E402


def scrambled_episodes(n, T, pairset, g, alpha=0.1):
    keys, vals = pairset
    P = keys.shape[0]
    x, y = episodes(n, T, pairset, g, alpha)
    for i in range(n):
        perm = torch.randperm(P, generator=g)
        x[i, 1:2 * P:2] = vals[perm]  # study values rebound; queries unchanged
    return x, y


@torch.no_grad()
def acc_scrambled(model, pairset, n=256, T=128, seed=0):
    g = torch.Generator().manual_seed(97_000 + seed)
    x, y = scrambled_episodes(n, T, pairset, g)
    p = model.forward_seq(x).argmax(-1)
    lab = y != IGNORE
    return float(((p == y) & lab).sum() / lab.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(100)
    setA, setB = fixed_sets()
    ka, va = setA
    kb, vb = setB
    result = {"scope": "memorization probe on fixed 16-pair MQAR",
              "key_overlap_AB": len(set(ka.tolist()) & set(kb.tolist())),
              "value_overlap_AB": len(set(va.tolist()) & set(vb.tolist())),
              "value_overlap_with_keys_A": len(set(va.tolist()) & set(ka.tolist()))}
    m = make("N5k:64", 1024, 1024)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(1000)
    m.train()
    for i in range(args.steps):
        x, y = episodes(32, 128, setA, g)
        out = m.forward_seq(x)
        loss = nn.functional.cross_entropy(out.reshape(-1, 1024), y.reshape(-1),
                                           ignore_index=IGNORE)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    result["normal_acc"] = round(acc_on(m, setA, T=128), 4)
    result["scrambled_acc"] = round(acc_scrambled(m, setA, T=128), 4)
    print(json.dumps(result, indent=2), flush=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
