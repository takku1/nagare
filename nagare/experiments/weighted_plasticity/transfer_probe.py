"""Q1 transfer probe: role-remapped MQAR on a frozen checkpoint (eval only).

Study phase order is swapped to value,key (original: key,value). Pair
statistics, vocab split, query placement, and labels are otherwise identical:
each adjacent pair still binds one key to one value; only the surface order
changes. Role labels are functional (pair-opening vs pair-completing), not
positional, so H-rel and H-role make opposite predictions on the same numbers.

H-rel (relevance): gate follows pair completion -> high on completing moves.
H-role (role detector): gate stays with the k->v surface transition, which
here OPENS pairs -> accuracy collapses toward the no-write baseline.

Read-only: loads final.pt, never trains, never modifies saved evidence.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from run import ROOT, build_model
from bench.tasks import IGNORE, mqar


def mqar_swapped(n, T, D, g, vocab=8192, alpha=0.1):
    """MQAR with study-phase order value,key. Same statistics as mqar."""
    assert 4 * D <= T
    half = vocab // 2
    x = torch.zeros(n, T, dtype=torch.long)
    y = torch.full((n, T), IGNORE, dtype=torch.long)
    keys = torch.stack([torch.randperm(half - 1, generator=g)[:D] + 1 for _ in range(n)])
    vals = torch.randint(half, vocab, (n, D), generator=g)
    x[:, 0:2 * D:2] = vals
    x[:, 1:2 * D:2] = keys
    pos = torch.arange(2 * D, T, dtype=torch.float)
    w = (pos - 2 * D + 1) ** (-alpha)
    for i in range(n):
        q = torch.multinomial(w, D, replacement=False, generator=g) + 2 * D
        x[i, q] = keys[i]
        y[i, q] = vals[i]
    return x, y


@torch.no_grad()
def probe(directory, n=64, seed_offset=0, clamp="none"):
    """clamp applies to the remapped arm only: force gate open on pair-
    completing study moves ('completing') or every study move ('study').
    Diagnostic intervention (no learning): separates gate rejection as the
    blocker from downstream direction-lock in storage/retrieval."""
    manifest = json.loads((directory / "manifest.json").read_text())
    args = manifest["args"]
    model = build_model(args["model"], args["vocab"])
    model.load_state_dict(torch.load(directory / "final.pt", weights_only=True, map_location="cpu"))
    model.eval()
    out = {}
    for label, gen in (("original", mqar), ("remapped", mqar_swapped)):
        generator = torch.Generator().manual_seed(60000 + args["seed"] + seed_offset)
        x, y = gen(n, args["train_len"], args["kv"], generator, args["vocab"])
        kv = args["kv"]
        state = model.init_state(n)
        stats = defaultdict(lambda: defaultdict(float))
        correct = total = 0
        for t in range(x.shape[1]):
            z, store, previous, covariance = state
            drive = model.E[x[:, t]]
            previous = torch.zeros_like(drive) if previous is None else previous
            weight = torch.sigmoid(drive @ model.dw_ev + z @ model.dw_eu + model.dw_eb)
            role = torch.full((n,), 4, dtype=torch.long)
            if t < 2 * kv:
                if t == 0:
                    role[:] = 0  # study start
                else:
                    # Completion is positional (second token of a pair), not
                    # directional: odd t completes in BOTH orders. A 2026-12-12
                    # audit caught this arm mirroring the codes with the token
                    # order; see test_probe_labels.py. Do not reintroduce label
                    # mirroring here.
                    role[:] = 1 if t % 2 else 2
            else:
                role[y[:, t] != IGNORE] = 3
                if t:
                    role[(y[:, t] == IGNORE) & (x[:, t - 1] != 0)] = 5
            # Canonical names: 1 = pair-completing, 2 = pair-opening in both.
            names = {0: "start", 1: "pair_completing", 2: "pair_opening",
                     3: "query", 4: "filler_to_filler", 5: "nonfiller_to_filler"}
            energy = previous.square().sum(-1)
            force = clamp != "none" and label == "remapped" and t < 2 * kv and (
                clamp == "study" or bool((role == 1).all()))
            if force:
                # Diagnostic force-write: saturate the shared write-gate bias
                # for this uniform-role step, then restore. Changes the S
                # trajectory (real intervention); learns nothing.
                saved = model.dw_eb.detach().clone()
                # Measured gate-dot range on this checkpoint is |.|<=9.3, so
                # +25 saturates the sigmoid (>=15.7 preactivation) on every sample.
                model.dw_eb.data.fill_(25.0)
                next_state = model.step(state, drive)
                model.dw_eb.data.copy_(saved)
            else:
                next_state = model.step(state, drive)
            predicted = model.out(next_state[0]).argmax(-1)
            queried = y[:, t] != IGNORE
            correct += int(((predicted == y[:, t]) & queried).sum())
            total += int(queried.sum())
            for code, name in names.items():
                mask = role == code
                if not mask.any():
                    continue
                entry = stats[name]
                entry["count"] += int(mask.sum())
                entry["weight_sum"] += weight[mask].sum().item()
                entry["key_energy"] += energy[mask].sum().item()
                entry["accepted_key_energy"] += (weight[mask] * energy[mask]).sum().item()
            state = next_state
        roles = {name: {"count": int(v["count"]),
                        "mean_gate": v["weight_sum"] / v["count"],
                        "key_energy": v["key_energy"],
                        "accepted_key_energy": v["accepted_key_energy"]}
                 for name, v in stats.items()}
        out[label] = {"token_accuracy": correct / total, "roles": roles, "clamp": clamp if label == "remapped" else "none"}
    return {"model": args["model"], "seed": args["seed"], "episodes": n,
            "scope": "frozen-checkpoint transfer probe; remapped shares statistics, flips surface order",
            **out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--clamp", choices=("none", "completing", "study"), default="none")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = probe(args.directory, n=args.episodes, clamp=args.clamp)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for label in ("original", "remapped"):
        r = result[label]
        print(label, "acc", round(r["token_accuracy"], 4),
              "gates", {k: round(v["mean_gate"], 4) for k, v in r["roles"].items()}, flush=True)
