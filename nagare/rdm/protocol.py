"""Canonical training protocol for the now-key arms (theory §4.4; archive/2026-12-11-nagare-pre-core/experiments/nooracle.py is its first use).

Phase 1  distractPmix, oracle-faded gate: g = (1 - f) oracle + f learned, f ramped 0 -> 1 over the first `ramp`
         of training, then fully learned. The oracle is a teacher only: it is switched off before any evaluation.
Phase 2  reselectmix fine-tune at a lower learning rate, learned gate only (no oracle anywhere).
Arms without a learned gate (N0, A2) get the same two phases with plain training, so budgets match.
"""
from __future__ import annotations

import torch

from rdm import probes
from rdm.tasks import SUITE


def train_fade(m, task, steps, seed, lr=3e-3, batch=64, ramp=0.6, schedule="linear"):
    """schedule "linear": f ramps 0 -> 1 over the first `ramp` fraction of training; "abrupt": f = 0 (oracle gate only) for the
    first `ramp` fraction of training, then f = 1 at once (the control for gradual fading)."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    fn = SUITE[task][0]
    m.train()
    losses = []
    for i in range(steps):
        m.now_fade = (min(1.0, i / max(1.0, ramp * steps)) if schedule == "linear"
                      else float(i >= ramp * steps))
        x, y, *_ = fn(batch, g)
        loss = torch.nn.functional.cross_entropy(m(x), y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    m.now_fade = None
    k = min(50, max(1, steps // 4))
    return dict(loss_first=sum(losses[:k]) / k, loss_last=sum(losses[-k:]) / k)


def learned_gate(m) -> bool:
    return getattr(m, "now", "none") == "learned"


def phase1(m, seed, steps=2500, fade=True, schedule="linear"):
    """schedule: linear (default) | abrupt | none (learned gate from step 0, no teacher)."""
    if fade and learned_gate(m) and schedule != "none":
        tr = train_fade(m, "distractPmix", steps, seed, schedule=schedule)
    else:
        tr = probes.train(m, "distractPmix", steps, seed)
    m.now_fade = None
    return tr


def phase2(m, seed, steps=2000):
    m.now_fade = None
    m.train()
    return probes.train(m, "reselectmix", steps, seed + 7, lr=1e-3)
