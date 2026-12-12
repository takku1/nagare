"""Value-of-adaptation ablations on a trained byte-LM checkpoint (eval only).

Modes (all frozen weights, no learning):
  intact        normal stepping (plasticity + decay as trained)
  no_write      write=False every step (store only decays; tests new writes)
  frozen        write=False, decay=False (static store; tests adaptation)
  reset_K       zero the fast store S every K steps (tests persistent relations)
Reports next-byte accuracy overall, by position quartile, at several lengths,
plus the write-gate distribution on bytes (no vocab bands exist here).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.run import make  # noqa: E402
from lm.corpus import sample_windows  # noqa: E402


@torch.no_grad()
def run_arm(model, x, y, mode, reset_every=0):
    state = model.init_state(x.shape[0])
    correct = total = 0
    gates, pos_correct, pos_total = [], [0, 0, 0, 0], [0, 0, 0, 0]
    T = x.shape[1]
    for t in range(T):
        if reset_every and t and t % reset_every == 0:
            z, S, dp, Pm = state
            state = (z, torch.zeros_like(S), dp, Pm)
        z, store, previous, covariance = state
        drive = model.E[x[:, t]]
        if mode in ("no_write", "frozen"):
            w = torch.sigmoid(drive @ model.dw_ev + z @ model.dw_eu + model.dw_eb)
            gates.extend(w.detach().cpu().tolist())
        if mode == "intact":
            state = model.step(state, drive)
        elif mode == "no_write":
            state = model.step(state, drive, write=False)
        elif mode == "frozen":
            state = model.step(state, drive, write=False, decay=False)
        elif mode == "reset":
            state = model.step(state, drive)
        else:
            raise ValueError(mode)
        pred = model.out(state[0]).argmax(-1)
        hit = (pred == y[:, t]).float()
        correct += int(hit.sum())
        total += x.shape[0]
        q = min(3, 4 * t // T)
        pos_correct[q] += int(hit.sum())
        pos_total[q] += x.shape[0]
    out = {"token_accuracy": correct / total,
           "by_quartile": [round(c / m, 4) for c, m in zip(pos_correct, pos_total)]}
    if gates:
        import numpy as np
        a = np.array(gates)
        out["gate"] = {"mean": round(float(a.mean()), 4), "std": round(float(a.std()), 4),
                       "frac_open_gt_09": round(float((a > 0.9).mean()), 4),
                       "frac_closed_lt_01": round(float((a < 0.1).mean()), 4)}
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--lengths", default="64,128,256")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--reset-every", type=int, default=32)
    args = ap.parse_args()
    torch.set_num_threads(1)
    model = make(args.model, 256, 256)
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu"))
    model.eval()
    result = {"model": args.model, "episodes": args.episodes,
              "scope": "frozen-checkpoint ablations; no learning"}
    for L in (int(v) for v in args.lengths.split(",")):
        g = torch.Generator().manual_seed(60000 + args.seed + L)
        x, y = sample_windows(args.episodes, L + 1, g, "test")
        arm = {"intact": run_arm(model, x, y, "intact"),
               "no_write": run_arm(model, x, y, "no_write"),
               "frozen": run_arm(model, x, y, "frozen"),
               "reset": run_arm(model, x, y, "reset", args.reset_every)}
        result[f"len_{L}"] = arm
        print(f"L={L}", {k: round(v["token_accuracy"], 4) for k, v in arm.items()}, flush=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
