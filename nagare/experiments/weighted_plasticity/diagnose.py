"""Read-only transition-role diagnostics on trained acquisition-screen models.

Role labels are analysis instruments only and never reach model.step or gates.
Retrieval MSE is a probe, not a claim that the recurrent decoder must use the
raw drive code exactly. No parameter or saved evidence is modified.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

from run import ROOT, build_model, evaluate
from bench.tasks import IGNORE, mqar


@torch.no_grad()
def inspect(directory, n=64):
    manifest = json.loads((directory / "manifest.json").read_text())
    args = manifest["args"]
    model = build_model(args["model"], args["vocab"])
    model.load_state_dict(torch.load(directory / "final.pt", weights_only=True, map_location="cpu"))
    model.eval()
    generator = torch.Generator().manual_seed(50000 + args["seed"] + args["train_len"])
    x, y = mqar(n, args["train_len"], args["kv"], generator, args["vocab"])
    state = model.init_state(n)
    stats = defaultdict(lambda: defaultdict(float))
    correct = total = 0
    for t in range(x.shape[1]):
        z, store, previous, covariance = state
        drive = model.E[x[:, t]]
        previous = torch.zeros_like(drive) if previous is None else previous
        weight = torch.sigmoid(drive @ model.dw_ev + z @ model.dw_eu + model.dw_eb)
        retention = torch.sigmoid(model.lam_raw[None, :] +
                    (drive @ model.dw_lv + z @ model.dw_lu)[:, None]).mean(-1)
        role = torch.full((n,), 4, dtype=torch.long)  # filler/filler by default
        if t < 2 * args["kv"]:
            role[:] = 0 if t == 0 else (1 if t % 2 else 2)
        else:
            role[y[:, t] != IGNORE] = 3
            if t:
                role[(y[:, t] == IGNORE) & (x[:, t - 1] != 0)] = 5
        names = {0: "start", 1: "key_to_value", 2: "value_to_key",
                 3: "query", 4: "filler_to_filler", 5: "nonfiller_to_filler"}
        energy = previous.square().sum(-1)
        gain_ratio = None
        if model.rls:
            key = previous[:, model.nb]
            if covariance is None:
                covariance = torch.eye(model.deg).expand(n, model.N, model.deg, model.deg) / .01
            pk = (covariance @ key[..., None]).squeeze(-1)
            h = (key * pk).sum(-1)
            # At identical P, weighted gain / post-scaled gain = (1+h)/(1+w*h).
            gain_ratio = ((1 + h) / (1 + weight[:, None] * h)).mean(-1)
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
            entry["retention_sum"] += retention[mask].sum().item()
            entry["key_energy"] += energy[mask].sum().item()
            entry["accepted_key_energy"] += (weight[mask] * energy[mask]).sum().item()
            if gain_ratio is not None:
                entry["gain_ratio_sum"] += gain_ratio[mask].sum().item()
        state = next_state
    result = {}
    for role, values in stats.items():
        result[role] = {"count": int(values["count"]),
                        "mean_gate": values["weight_sum"] / values["count"],
                        "mean_retention": values["retention_sum"] / values["count"],
                        "key_energy": values["key_energy"],
                        "accepted_key_energy": values["accepted_key_energy"]}
        if "gain_ratio_sum" in values:
            result[role]["mean_weighted_vs_postscaled_gain_ratio_at_same_P"] = values["gain_ratio_sum"] / values["count"]
    return {"model": args["model"], "seed": args["seed"], "episodes": n,
            "token_accuracy": correct / total, "roles": result,
            "scope": "post-training observation on fixed evaluation inputs, not proof of causal mediation"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results/weighted_plasticity")
    parser.add_argument("--counterfactual", action="store_true",
                        help="also hold learned weights fixed and ablate the update equations")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = [inspect(args.root / name) for name in
            ("screen_N8-128_100", "screen_N8w-128_100", "screen_N5k-128_100", "screen_N5k-128-d72_100")]
    output = args.root / "gate_diagnostics.json"
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for row in rows:
        print(row["model"], "token", row["token_accuracy"],
              "gates", {k: round(v["mean_gate"], 4) for k, v in row["roles"].items()})
    if args.counterfactual:
        counterfactuals = []
        for trained in ("N8", "N8w"):
            directory = args.root / f"screen_{trained}-128_100"
            config = SimpleNamespace(**json.loads((directory / "manifest.json").read_text())["args"])
            model = build_model("N8w:128", config.vocab)
            model.load_state_dict(torch.load(directory / "final.pt", weights_only=True, map_location="cpu"))
            model.eval()
            for label, weight, residual in (("legacy", False, False), ("confidence_only", True, False),
                                             ("residual_only", False, True), ("both", True, True)):
                model.weight_confidence, model.residual_after_retention = weight, residual
                token, sequence = evaluate(model, "mqar", config.train_len, config.seed, config)
                row = {"trained_model": trained, "evaluation_update": label,
                       "token": token, "sequence": sequence, "slow_weights_fixed": True}
                counterfactuals.append(row)
                print(json.dumps(row), flush=True)
        (args.root / "counterfactual_updates.json").write_text(json.dumps(counterfactuals, indent=2), encoding="utf-8")
