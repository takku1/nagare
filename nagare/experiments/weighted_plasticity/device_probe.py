"""Validate CUDA outputs/gradients, then time the actual hard-MQAR workload."""
import argparse
import copy
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from run import build_model
from bench.tasks import mqar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="N5k:128:d32")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(100)
    cpu = build_model(args.model, 1024)
    gpu = copy.deepcopy(cpu).cuda()
    x, y = mqar(4, 128, 32, torch.Generator().manual_seed(2718), 1024)
    output_cpu, output_gpu = cpu.forward_seq(x), gpu.forward_seq(x.cuda())
    torch.testing.assert_close(output_cpu, output_gpu.cpu(), atol=3e-5, rtol=3e-4)
    loss_cpu = torch.nn.functional.cross_entropy(output_cpu.reshape(-1, 1024), y.reshape(-1), ignore_index=-100)
    loss_gpu = torch.nn.functional.cross_entropy(output_gpu.reshape(-1, 1024), y.cuda().reshape(-1), ignore_index=-100)
    loss_cpu.backward()
    loss_gpu.backward()
    max_gradient_difference = 0.
    for p, q in zip(cpu.parameters(), gpu.parameters()):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad.cpu(), atol=3e-5, rtol=3e-3)
            max_gradient_difference = max(max_gradient_difference, (p.grad - q.grad.cpu()).abs().max().item())
    result = {"model": args.model, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
              "cuda": torch.version.cuda, "tf32": False, "parity": "float32_outputs_and_gradients_within_tolerance",
              "max_output_difference": (output_cpu - output_gpu.cpu()).abs().max().item(),
              "max_gradient_difference": max_gradient_difference, "threads": 1,
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "times": {}}
    del output_cpu, output_gpu, loss_cpu, loss_gpu
    x, y = mqar(64, 256, 32, torch.Generator().manual_seed(2719), 1024)
    for name, model in (("cpu", cpu), ("cuda", gpu)):
        xx, yy = x.to(name), y.to(name)
        times = []
        for repetition in range(args.repetitions + 1):
            model.zero_grad(set_to_none=True)
            if name == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            logits = model.forward_seq(xx)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 1024), yy.reshape(-1), ignore_index=-100)
            loss.backward()
            if name == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if repetition:  # first is warmup
                times.append(elapsed)
            print(name, repetition, elapsed, flush=True)
            del logits, loss
        result["times"][name] = times
    result["median_speedup"] = statistics.median(result["times"]["cpu"]) / statistics.median(result["times"]["cuda"])
    result["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
