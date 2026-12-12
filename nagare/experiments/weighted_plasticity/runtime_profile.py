"""Runtime micro-profile of the N5k reference arm (eval only, CPU).

Reports wall time and token throughput for forward_seq on the frozen d32
checkpoint, plus a per-component breakdown of one step via discrete timers.
Not an end-to-end training benchmark. Backend, threads, and precision recorded.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from run import ROOT, build_model
from bench.tasks import mqar


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads((args.directory / "manifest.json").read_text())
    margs = manifest["args"]
    model = build_model(margs["model"], margs["vocab"])
    model.load_state_dict(torch.load(args.directory / "final.pt", weights_only=True, map_location="cpu"))
    model.eval()
    g = torch.Generator().manual_seed(9000)
    x, y = mqar(args.episodes, args.length, margs["kv"], g, margs["vocab"])
    # Warmup, then timed forward_seq passes (includes per-step Python loop).
    model.forward_seq(x[:, :8])
    times = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        out = model.forward_seq(x)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    tokens = args.episodes * args.length
    best = min(times)
    # Single-step component timing (100 steps, same batch).
    state = model.init_state(args.episodes)
    d = model.E[x[:, 0]]
    t0 = time.perf_counter()
    for _ in range(100):
        state = model.step(state, d)
    step_ms = (time.perf_counter() - t0) / 100 * 1000
    n_params = sum(p.numel() for p in model.parameters())
    result = {"model": margs["model"], "device": "cpu", "threads": 1,
              "torch": torch.__version__, "precision": "fp32",
              "episodes": args.episodes, "length": args.length,
              "eval_tokens_per_sec": round(tokens / best, 1),
              "eval_pass_seconds_best_of": round(best, 3),
              "single_step_ms_batch64": round(step_ms, 3),
              "parameters": n_params,
              "scope": "eval-only micro-profile; not a training benchmark"}
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
