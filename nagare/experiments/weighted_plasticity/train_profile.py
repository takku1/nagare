"""Training-step cost breakdown for one Nagare arm (tiny config, CPU).

Times forward_seq, loss+backward, clip, optimizer step, and zero_grad
separately over a few steps; reports per-token costs and an activation-memory
estimate. Profiling only; not a benchmark claim.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.run import batch, make  # noqa: E402 (bench harness, not the local run.py)
from types import SimpleNamespace


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="N5k:64")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--train-len", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    a = SimpleNamespace(task="lm", kv=8, vocab=256)
    m = make(args.model, 256, 256).to(args.device)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(0)
    x, y = batch("lm", args.batch, args.train_len, g, a)
    x, y = x.to(args.device), y.to(args.device)
    # Warmup.
    loss = nn.functional.cross_entropy(m.forward_seq(x).reshape(-1, 256), y.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    times = {"forward": [], "backward": [], "clip": [], "opt": [], "zero": []}
    t0 = time.perf_counter()
    for _ in range(args.steps):
        x, y = batch("lm", args.batch, args.train_len, g, a)
        x, y = x.to(args.device), y.to(args.device)
        s = time.perf_counter()
        out = m.forward_seq(x)
        loss = nn.functional.cross_entropy(out.reshape(-1, 256), y.reshape(-1))
        times["forward"].append(time.perf_counter() - s)
        s = time.perf_counter()
        opt.zero_grad()
        times["zero"].append(time.perf_counter() - s)
        s = time.perf_counter()
        loss.backward()
        times["backward"].append(time.perf_counter() - s)
        s = time.perf_counter()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        times["clip"].append(time.perf_counter() - s)
        s = time.perf_counter()
        opt.step()
        times["opt"].append(time.perf_counter() - s)
    total = time.perf_counter() - t0
    toks = args.steps * args.batch * (args.train_len - 1)
    import numpy as np

    def tick():
        if args.device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()
    # Re-time one step with proper GPU synchronization for an honest number.
    x, y = batch("lm", args.batch, args.train_len, g, a)
    x, y = x.to(args.device), y.to(args.device)
    tick()
    s = tick()
    out = m.forward_seq(x)
    loss = nn.functional.cross_entropy(out.reshape(-1, 256), y.reshape(-1))
    fwd = tick() - s
    opt.zero_grad()
    s = tick()
    loss.backward()
    bwd = tick() - s
    result = {k: round(float(np.median(v)) * 1000, 3) for k, v in times.items()}
    result.update({"model": args.model, "device": args.device, "threads": 1,
                   "sync_forward_ms": round(fwd * 1000, 3),
                   "sync_backward_ms": round(bwd * 1000, 3),
                   "median_step_ms": round(sum(result.values()), 3),
                   "train_tok_per_sec": round(toks / total, 1),
                   "params": sum(p.numel() for p in m.parameters()),
                   "scope": "tiny-config micro-profile; per-step loop cost included"})
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
