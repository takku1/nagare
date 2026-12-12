"""Direct profiler attribution for one training step (torch.profiler, CPU+CUDA).

Splits wall time into: GPU kernel execution, CUDA memcpy/memset, CPU-side
Python/overhead (wall minus GPU-busy), and autograd bookkeeping share.
Short config; attribution, not a benchmark.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.run import batch, make  # noqa: E402
from types import SimpleNamespace


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="N5k:64")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--train-len", type=int, default=64)
    ap.add_argument("--steps", type=int, default=5)
    args = ap.parse_args()
    a = SimpleNamespace(task="lm", kv=8, vocab=256)
    m = make(args.model, 256, 256).to(args.device)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(0)
    acts = [ProfilerActivity.CPU]
    if args.device == "cuda":
        acts.append(ProfilerActivity.CUDA)
    with profile(activities=acts, record_shapes=False, profile_memory=False) as prof:
        t0 = time.perf_counter()
        for _ in range(args.steps):
            x, y = batch("lm", args.batch, args.train_len, g, a)
            x, y = x.to(args.device), y.to(args.device)
            out = m.forward_seq(x)
            loss = nn.functional.cross_entropy(out.reshape(-1, 256), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if args.device == "cuda":
            torch.cuda.synchronize()
        wall = time.perf_counter() - t0
    table = prof.key_averages()
    kernel_ms = 0.0
    memcpy_ms = 0.0
    autograd_ms = 0.0
    top_cuda = []
    for evt in table:
        name = evt.key.lower()
        self_cuda = (evt.self_device_time_total or 0) / 1000.0
        if "memcpy" in name or "memset" in name:
            memcpy_ms += self_cuda
        elif "kernel" in name or "elementwise" in name or "gemm" in name or "cudnn" in name or "gemv" in name or "reduce" in name or "softmax" in name:
            kernel_ms += self_cuda
            top_cuda.append((evt.key, round(self_cuda, 3)))
        if "autograd" in name or "backward" in name:
            autograd_ms += (evt.self_cpu_time_total or 0) / 1000.0
    top_cuda.sort(key=lambda r: -r[1])
    gpu_busy = (kernel_ms + memcpy_ms) / 1000.0
    result = {"model": args.model, "device": args.device, "steps": args.steps,
              "wall_ms_per_step": round(wall / args.steps * 1000, 2),
              "kernel_ms_per_step": round(kernel_ms / args.steps, 3),
              "memcpy_ms_per_step": round(memcpy_ms / args.steps, 3),
              "gpu_busy_fraction": round(gpu_busy / (wall / args.steps), 4) if wall else 0.0,
              "autograd_cpu_ms_per_step": round(autograd_ms / args.steps, 3),
              "top_cuda_kernels": top_cuda[:12]}
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
