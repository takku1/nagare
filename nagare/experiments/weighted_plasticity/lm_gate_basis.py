"""Gate-basis analysis on bytes (read-only, frozen LM checkpoint).

Records per-step write gates alongside drive byte, previous byte, position,
and byte class (whitespace, alpha, other-printable, other). Answers what the
sparse gate selects on now that vocab bands are gone. No training.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.run import make  # noqa: E402
from lm.corpus import sample_windows  # noqa: E402


def byte_class(b: int) -> str:
    if b in (10, 13, 32):
        return "ws"
    if 97 <= b <= 122 or 65 <= b <= 90:
        return "alpha"
    if 32 < b < 127:
        return "punct"
    return "nonprint"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()
    torch.set_num_threads(1)
    model = make(args.model, 256, 256)
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu"))
    model.eval()
    g = torch.Generator().manual_seed(61000 + args.seed)
    x, _ = sample_windows(args.episodes, args.length + 1, g, "test")
    state = model.init_state(args.episodes)
    by_class = defaultdict(lambda: [0.0, 0])
    by_byte = defaultdict(lambda: [0.0, 0])
    by_pos = defaultdict(lambda: [0.0, 0])
    trans = defaultdict(lambda: [0.0, 0])  # (prev_class, drive_class) -> [sum, n]
    for t in range(x.shape[1]):
        z, store, previous, covariance = state
        drive = model.E[x[:, t]]
        w = torch.sigmoid(drive @ model.dw_ev + z @ model.dw_eu + model.dw_eb)
        wv = w.detach().cpu().tolist()
        xt = x[:, t].tolist()
        xp = x[:, t - 1].tolist() if t else [None] * len(xt)
        for i in range(len(xt)):
            b = xt[i]
            by_class[byte_class(b)][0] += wv[i]
            by_class[byte_class(b)][1] += 1
            by_byte[b][0] += wv[i]
            by_byte[b][1] += 1
            by_pos[t // 16][0] += wv[i]
            by_pos[t // 16][1] += 1
            if xp[i] is not None:
                k = (byte_class(xp[i]), byte_class(b))
                trans[k][0] += wv[i]
                trans[k][1] += 1
        state = model.step(state, drive)
    result = {"model": args.model, "episodes": args.episodes, "length": args.length,
              "scope": "frozen-checkpoint gate census; no learning",
              "by_class": {k: round(s / n, 4) for k, (s, n) in by_class.items()},
              "by_pos_block16": {k: round(s / n, 4) for k, (s, n) in sorted(by_pos.items())},
              "by_transition": {f"{a}>{b}": round(s / n, 4) for (a, b), (s, n) in sorted(trans.items())},
              "top_bytes": sorted(((b, round(s / n, 4), n) for b, (s, n) in by_byte.items()
                                   if n > 20), key=lambda r: -r[1])[:15],
              "bottom_bytes": sorted(((b, round(s / n, 4), n) for b, (s, n) in by_byte.items()
                                      if n > 20), key=lambda r: r[1])[:15]}
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "top_bytes" and k != "bottom_bytes"},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
