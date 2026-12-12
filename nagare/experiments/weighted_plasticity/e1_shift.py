"""E1 regime shift: English-trained checkpoints meet German bytes.

Phase A (eval-only, frozen): next-byte accuracy/bits on DE windows for N5k
intact / no_write / frozen and the GRU control. Measures transfer gap.
Phase B (short continued training, same data for all): 500 steps on DE bytes
from each saved checkpoint, logging loss; then gate census on DE before/after
for N5k. Measures adaptation speed and gate re-specialization.
Confound control: report bits/byte deltas (raw byte entropy differs by
language), not just accuracy.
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
from lm_gate_basis import byte_class  # noqa: E402 (same directory)


DE_FILE = Path(r"Z:\ldgn\brain\gestalt\raw\psychologische-forschung-v1-1921-de.txt")


def de_windows(n, length, generator, split="test"):
    raw = DE_FILE.read_bytes()
    lo, hi = (0, int(len(raw) * 0.8)) if split == "train" else (int(len(raw) * 0.85), len(raw))
    starts = torch.randint(lo, hi - length, (n,), generator=generator).tolist()
    buf = bytearray(n * length)
    for i, s in enumerate(starts):
        buf[i * length:(i + 1) * length] = raw[s:s + length]
    x = torch.tensor(buf, dtype=torch.long).reshape(n, length)
    return x[:, :-1].contiguous(), x[:, 1:].contiguous()


@torch.no_grad()
def evaluate(model, x, y, mode="intact", reset_every=0):
    state = model.init_state(x.shape[0])
    correct = total = 0
    for t in range(x.shape[1]):
        if reset_every and t and t % reset_every == 0:
            z, S, dp, Pm = state
            state = (z, torch.zeros_like(S), dp, Pm)
        if mode == "intact":
            state = model.step(state, model.E[x[:, t]])
        elif mode == "no_write":
            state = model.step(state, model.E[x[:, t]], write=False)
        elif mode == "frozen":
            state = model.step(state, model.E[x[:, t]], write=False, decay=False)
        else:
            raise ValueError(mode)
        hit = (model.out(state[0]).argmax(-1) == y[:, t]).float()
        correct += int(hit.sum())
        total += x.shape[0]
    return correct / total


@torch.no_grad()
def gate_census(model, x):
    from collections import defaultdict
    stats = defaultdict(lambda: [0.0, 0])
    state = model.init_state(x.shape[0])
    for t in range(x.shape[1]):
        z, store, previous, covariance = state
        drive = model.E[x[:, t]]
        w = torch.sigmoid(drive @ model.dw_ev + z @ model.dw_eu + model.dw_eb)
        for b, wv in zip(x[:, t].tolist(), w.detach().cpu().tolist()):
            s = stats[byte_class(b)]
            s[0] += wv
            s[1] += 1
        state = model.step(state, drive)
    return {k: round(s / n, 4) for k, (s, n) in stats.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n5k", type=Path, required=True)
    ap.add_argument("--gru", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--adapt-steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    torch.set_num_threads(1)
    n5k = make("N5k:64", 256, 256)
    n5k.load_state_dict(torch.load(args.n5k, weights_only=True, map_location="cpu"))
    gru = make("GRU:64", 256, 256)
    gru.load_state_dict(torch.load(args.gru, weights_only=True, map_location="cpu"))
    result = {"scope": "E1 regime shift; eval-only transfer + short continued training",
              "de_bytes": DE_FILE.stat().st_size}
    g = torch.Generator().manual_seed(77000)
    x, y = de_windows(args.episodes, args.length + 1, g, "test")
    for m, name in ((n5k, "n5k"), (gru, "gru")):
        m.eval()
        with torch.no_grad():
            out = m.forward_seq(x)
            loss = float(nn.functional.cross_entropy(out.reshape(-1, 256), y.reshape(-1)))
            acc = float(((out.argmax(-1) == y).float().mean()))
        result[f"transfer_{name}"] = {"token_accuracy": round(acc, 4),
                                      "loss_nats": round(loss, 4),
                                      "bits_per_byte": round(loss / 0.6931471805599453, 4)}
        print("transfer", name, round(acc, 4), round(loss, 3), flush=True)
    n5k.eval()
    with torch.no_grad():
        gate_before, acc_before = gate_census(n5k, x), None
        acc_before = evaluate(n5k, x, y, "intact")
        acc_nowrite = evaluate(n5k, x, y, "no_write")
        acc_frozen = evaluate(n5k, x, y, "frozen")
    result["transfer_n5k_modes"] = {"intact": round(acc_before, 4),
                                    "no_write": round(acc_nowrite, 4),
                                    "frozen": round(acc_frozen, 4)}
    result["gate_on_de_before"] = gate_before
    # Phase B: continued training on DE bytes, identical data + schedule.
    curves = {}
    t0 = time.time()
    for m, name in ((n5k, "n5k"), (gru, "gru")):
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        g2 = torch.Generator().manual_seed(78000)
        losses = []
        for i in range(args.adapt_steps):
            xb, yb = de_windows(args.batch, 65, g2, "train")
            out = m.forward_seq(xb)
            loss = nn.functional.cross_entropy(out.reshape(-1, 256), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if (i + 1) % 100 == 0:
                losses.append([i + 1, round(float(loss.detach()), 4)])
        curves[name] = losses
        print("adapted", name, losses[-1] if losses else None, flush=True)
    result["adapt_curves_loss_nats"] = curves
    result["adapt_seconds"] = round(time.time() - t0, 1)
    n5k.eval()
    with torch.no_grad():
        g3 = torch.Generator().manual_seed(77001)
        x2, _ = de_windows(args.episodes, args.length + 1, g3, "test")
        result["gate_on_de_after"] = gate_census(n5k, x2)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "adapt_curves_loss_nats"},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
