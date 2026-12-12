"""Isolated Chili Crisp fixture: exact rank-one factorization, same workload.

Copy this file and rdm/baselines.py into each fixture; mode.json contains
{"rank_one": false} for baseline and true for candidate. No model training.
"""
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch
from baselines import GDNLayer

torch.set_num_threads(1)
torch.manual_seed(723)
mode = json.loads(Path("mode.json").read_text())["rank_one"]
model = GDNLayer(64, 64, retention_init=.999, rank_one=mode)
x = torch.randn(8, 128, 64)
for _ in range(12):
    model.zero_grad(set_to_none=True)
    out, _ = model(x)
    loss = out.square().mean()
    loss.backward()
    assert torch.isfinite(loss)
assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
print('{"workload":"GDN64_B8_T128_forward_backward_x12","finite":true}')
