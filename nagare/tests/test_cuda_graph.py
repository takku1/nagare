"""Repeated changed-input optimizer parity, not just an initial graph replay."""
import copy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/weighted_plasticity"))
from run import build_model
from cuda_graph import CapturedBackward
from bench.tasks import mqar


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime unavailable")
@pytest.mark.parametrize("spec", ("N5k:32", "N8w:32"))
def test_capture_matches_changed_input_gradients_and_optimizer_steps(spec):
    torch.manual_seed(96)
    torch.backends.cuda.matmul.allow_tf32 = False
    eager = build_model(spec, 64).cuda()
    captured = copy.deepcopy(eager)
    g = torch.Generator().manual_seed(17)
    x, y = mqar(4, 32, 4, g, 64)
    replay = CapturedBackward(captured, x, y)
    opt_e = torch.optim.AdamW(eager.parameters(), lr=.003, weight_decay=.1)
    opt_c = torch.optim.AdamW(captured.parameters(), lr=.003, weight_decay=.1)
    for step in range(4):
        x, y = mqar(4, 32, 4, g, 64)
        opt_e.zero_grad()
        logits = eager.forward_seq(x.cuda())
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 64), y.cuda().reshape(-1), ignore_index=-100)
        loss.backward()
        graph_loss = replay(x, y)
        torch.testing.assert_close(graph_loss, loss, atol=2e-6, rtol=2e-5)
        for p, q in zip(eager.parameters(), captured.parameters()):
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=2e-3)
        for optimizer in (opt_e, opt_c):
            optimizer.param_groups[0]["lr"] = .003 * (.8 ** step)
        torch.nn.utils.clip_grad_norm_(eager.parameters(), 1.)
        torch.nn.utils.clip_grad_norm_(captured.parameters(), 1.)
        opt_e.step()
        opt_c.step()
        for p, q in zip(eager.parameters(), captured.parameters()):
            torch.testing.assert_close(p, q, atol=3e-5, rtol=3e-4)
