"""Iteration-2 probes: separate pair-phase from relational completion (Q1 residue).

Aperiodic: study pairs placed with random filler gaps (and random within-pair
order in the 'flip' arm), breaking the fixed odd-t phase of standard MQAR.
If the gate follows completion, acceptance stays on completing transitions at
arbitrary positions; if it follows phase, it stays on odd positions.

Bandswap: keys drawn from the upper vocab half, values from the lower half
(excl. 0), standard k,v order. Tests whether the gate carries a token-band
component (cf. start-gate 0.57 key vs 1.0 value at identical phase).

Eval-only on a frozen checkpoint. No training, no saved evidence modified.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from run import ROOT, build_model
from bench.tasks import IGNORE


def gen_study(n, T, D, g, vocab=8192, alpha=0.1, gaps=False, flip=False, bandswap=False):
    half = vocab // 2
    x = torch.zeros(n, T, dtype=torch.long)
    y = torch.full((n, T), IGNORE, dtype=torch.long)
    role = torch.full((n, T), 4, dtype=torch.long)  # default filler_to_filler
    if bandswap:
        keys = torch.stack([half + torch.randperm(half - 1, generator=g)[:D] + 1 for _ in range(n)])
        vals = torch.randint(1, half, (n, D), generator=g)
    else:
        keys = torch.stack([torch.randperm(half - 1, generator=g)[:D] + 1 for _ in range(n)])
        vals = torch.randint(half, vocab, (n, D), generator=g)
    for i in range(n):
        order = torch.randperm(D, generator=g)
        t = 0
        first = True
        for d in order:
            if gaps:
                t += int(torch.randint(0, 4, (1,), generator=g))
            a, b = keys[i, d], vals[i, d]
            if flip and bool(torch.randint(0, 2, (1,), generator=g)):
                a, b = b, a
                completing_is_kv = False
            else:
                completing_is_kv = True
            x[i, t], x[i, t + 1] = a, b
            role[i, t] = 0 if first else 2  # start or pair-opening
            role[i, t + 1] = 1  # pair-completing
            first = False
            t += 2
        study_end = t
        pos = torch.arange(study_end, T, dtype=torch.float)
        w = (pos - study_end + 1) ** (-alpha)
        q = torch.multinomial(w, D, replacement=False, generator=g) + study_end
        x[i, q] = keys[i]
        y[i, q] = vals[i]
    for t in range(T):
        qmask = y[:, t] != IGNORE
        role[qmask, t] = 3
        if t:
            nmask = (~qmask) & (x[:, t - 1] != 0) & (role[:, t] == 4)
            role[nmask, t] = 5
    return x, y, role


NAMES = {0: "start", 1: "pair_completing", 2: "pair_opening",
         3: "query", 4: "filler_to_filler", 5: "nonfiller_to_filler"}


@torch.no_grad()
def run_arm(model, args, gen_kw, n=64, seed=70000):
    g = torch.Generator().manual_seed(seed + args["seed"])
    x, y, role = gen_study(n, args["train_len"], args["kv"], g, args["vocab"], **gen_kw)
    state = model.init_state(n)
    stats = defaultdict(lambda: defaultdict(float))
    samples = defaultdict(list)
    from collections import defaultdict as dd
    tokstats = dd(lambda: dd(lambda: [0.0, 0]))
    correct = total = 0
    for t in range(x.shape[1]):
        z, store, previous, covariance = state
        drive = model.E[x[:, t]]
        previous = torch.zeros_like(drive) if previous is None else previous
        weight = torch.sigmoid(drive @ model.dw_ev + z @ model.dw_eu + model.dw_eb)
        energy = previous.square().sum(-1)
        next_state = model.step(state, drive)
        predicted = model.out(next_state[0]).argmax(-1)
        queried = y[:, t] != IGNORE
        correct += int(((predicted == y[:, t]) & queried).sum())
        total += int(queried.sum())
        for code, name in NAMES.items():
            mask = role[:, t] == code
            if not mask.any():
                continue
            e = stats[name]
            e["count"] += int(mask.sum())
            e["weight_sum"] += weight[mask].sum().item()
            e["key_energy"] += energy[mask].sum().item()
            e["accepted_key_energy"] += (weight[mask] * energy[mask]).sum().item()
            wvals = weight[mask].detach().cpu().tolist()
            samples[name].extend(wvals)
            for tok_id, wval in zip(x[mask, t].tolist(), wvals):
                te = tokstats[name][tok_id]
                te[0] += wval
                te[1] += 1
        state = next_state
    import numpy as np
    roles = {}
    for k, v in stats.items():
        a = np.array(samples[k])
        roles[k] = {"count": int(v["count"]), "mean_gate": v["weight_sum"] / v["count"],
                    "std_gate": float(a.std()),
                    "quantiles_0_25_50_75_100": [float(q) for q in np.quantile(a, [0, .25, .5, .75, 1])],
                    "frac_open_gt_09": float((a > 0.9).mean()),
                    "frac_closed_lt_01": float((a < 0.1).mean())}
    pertoken = {k: {str(tok): round(s / c, 4) for tok, (s, c) in d.items() if c > 0}
                for k, d in tokstats.items()
                if k in ("start", "pair_completing", "pair_opening")}
    return {"token_accuracy": correct / total, "roles": roles,
            "per_token_study_gate_mean": pertoken}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads((args.directory / "manifest.json").read_text())
    margs = manifest["args"]
    model = build_model(margs["model"], margs["vocab"])
    model.load_state_dict(torch.load(args.directory / "final.pt", weights_only=True, map_location="cpu"))
    model.eval()
    result = {"model": margs["model"], "seed": margs["seed"], "episodes": args.episodes,
              "scope": "frozen-checkpoint iteration-2 probes; see research record for predictions"}
    arms = {"standard": {}, "aperiodic": {"gaps": True},
            "aperiodic_flip": {"gaps": True, "flip": True}, "bandswap": {"bandswap": True}}
    for label, kw in arms.items():
        r = run_arm(model, margs, kw, n=args.episodes)
        result[label] = r
        print(label, "acc", round(r["token_accuracy"], 4),
              "gates", {k: round(v["mean_gate"], 4) for k, v in r["roles"].items()}, flush=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
