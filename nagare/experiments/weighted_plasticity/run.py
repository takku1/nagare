"""Matched development training for existing arms and experimental weighted RLS.

Independent initialization/training per invocation; identical data, AdamW and
schedule to bench/run.py. Unique output directories preserve original evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("NAGARE_THREADS", "1")
import torch
from torch import nn

from bench.run import batch, evaluate, make
from rdm.weighted_plasticity import WeightedNagare
from cuda_graph import CapturedBackward


def build_model(spec, vocab):
    kind, *shape = spec.split(":")
    if kind in ("N8w", "N8wf", "N8wg", "N8wr", "N8legacy"):
        return WeightedNagare(vocab, vocab, int(shape[0]),
            degree=int(shape[1][1:]) if len(shape) > 1 else 8,
            now="learned", gated=True, recommit="symbol", dyn=True,
            forget_confidence=kind == "N8wf",
            weight_confidence=kind not in ("N8wr", "N8legacy"),
            residual_after_retention=kind not in ("N8wg", "N8legacy"))
    return make(spec, vocab, vocab)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, choices=(100, 101, 102), required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--train-len", type=int, default=64)
    parser.add_argument("--kv", type=int, default=8)
    parser.add_argument("--vocab", type=int, default=256)
    parser.add_argument("--lr", type=float, default=.003)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.kv) <= 0 or 4 * args.kv > args.train_len:
        parser.error("positive budgets and train-len >= 4*kv required")
    if args.cuda_graph and args.device != "cuda":
        parser.error("--cuda-graph requires --device cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable in this Python environment")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    args.task, args.curriculum = "mqar", 0.
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = build_model(args.model, args.vocab).to(args.device)
    sources = [Path(__file__), Path(__file__).with_name("cuda_graph.py"),
               ROOT / "rdm/core.py", ROOT / "rdm/weighted_plasticity.py", ROOT / "rdm/baselines.py",
               ROOT / "rdm/medium.py", ROOT / "bench/run.py", ROOT / "bench/tasks.py"]
    metadata = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                "python": platform.python_version(), "torch": torch.__version__, "threads": 1,
                "device": args.device, "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
                "tf32": False if args.device == "cuda" else None,
                "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "params": sum(p.numel() for p in model.parameters()),
                "state_reals": model.state_reals() if hasattr(model, "state_reals") else model.state}
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for path in sources:
        destination = args.output / "sources" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.1)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i:
        min(1., (i + 1) / (.1 * args.steps)) * .5 * (1 + math.cos(math.pi * min(1., i / args.steps))))
    generator = torch.Generator().manual_seed(args.seed)
    started = time.time()
    model.train()
    captured = None
    if args.cuda_graph:
        prototype = batch("mqar", args.batch, args.train_len, torch.Generator().manual_seed(args.seed), args)
        captured = CapturedBackward(model, *prototype)
        print(json.dumps({"capture_seconds": round(time.time() - started, 2)}), flush=True)
    with (args.output / "training.jsonl").open("x", encoding="utf-8") as trace:
        for step in range(args.steps):
            x, y = batch("mqar", args.batch, args.train_len, generator, args)
            x, y = x.to(args.device), y.to(args.device)
            if captured is None:
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model.forward_seq(x).reshape(-1, args.vocab), y.reshape(-1), ignore_index=-100)
            else:
                loss = captured(x, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss at step {step + 1}")
            if captured is None:
                loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"nonfinite gradient at step {step + 1}")
            optimizer.step()
            schedule.step()
            if (step + 1) % 50 == 0 or step + 1 == args.steps:
                row = {"step": step + 1, "loss": loss.item(), "grad_norm": grad_norm.item(), "seconds": round(time.time() - started, 2)}
                trace.write(json.dumps(row) + "\n")
                trace.flush()
                print(json.dumps(row), flush=True)
            if args.checkpoint_every > 0 and (step + 1) % args.checkpoint_every == 0:
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "schedule": schedule.state_dict(), "generator": generator.get_state(),
                            "torch_rng": torch.get_rng_state(), "step": step + 1,
                            "cuda_rng": torch.cuda.get_rng_state_all() if args.device == "cuda" else None},
                           args.output / f"checkpoint_{step + 1}.pt")
    model.eval()
    token, sequence = evaluate(model, "mqar", args.train_len, args.seed, args)
    result = {"task": "mqar", "model": args.model, "seed": args.seed, "steps": args.steps,
              "device": args.device, "cuda_graph": args.cuda_graph, "torch": torch.__version__,
              "batch": args.batch, "lr": args.lr, "train_len": args.train_len, "kv": args.kv,
              "vocab": args.vocab, "curriculum": 0., "params": metadata["params"],
              "state": metadata["state_reals"], "final_loss": loss.item(),
              "acc": {str(args.train_len): {"token": token, "sequence": sequence}},
              "seconds": round(time.time() - started, 2), "status": "development"}
    torch.save(model.state_dict(), args.output / "final.pt")
    (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
