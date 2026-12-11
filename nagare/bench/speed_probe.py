"""Deterministic speed probe for chilicrisp: trains an arm for a few steps on MQAR and prints rounded losses and a
logit checksum, so a faster candidate must reproduce the same numbers. py bench/speed_probe.py [arm] [steps] [--profile]"""
from __future__ import annotations
import os
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(int(os.environ.get("NAGARE_THREADS", "1")))
from bench.tasks import mqar  # noqa: E402
from rdm.core import build_core  # noqa: E402

arm = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "N5k"
steps = int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else 20
V, T, KV, B = 256, 64, 8, 32
torch.manual_seed(0)
m = build_core(arm, V + 1, V, 128)
opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
g = torch.Generator().manual_seed(1)
x, y = mqar(B, T, KV, g, vocab=V)


def step():
    out = m.forward_seq(x)
    mask = y != -100
    loss = torch.nn.functional.cross_entropy(out[mask], y[mask])
    opt.zero_grad(); loss.backward(); opt.step()
    return float(loss.detach())


if "--profile" in sys.argv:
    from torch.profiler import profile
    step()
    with profile() as prof:
        step()
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=18))
    sys.exit()
import time as _t
_t0 = _t.process_time()
losses = [step() for _ in range(steps)]
print(f"step_seconds {(_t.process_time() - _t0) / steps:.3f}", file=sys.stderr)
with torch.no_grad():
    chk = float(m.forward_seq(x).double().abs().sum())
print(" ".join(f"{v:.4f}" for v in losses))
print(f"checksum {chk:.1f}")   # 1 decimal: gradient summation order moves the 8th digit
