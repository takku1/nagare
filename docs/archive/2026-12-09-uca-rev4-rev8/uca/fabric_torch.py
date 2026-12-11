"""Trainable UCA-Fabric v0.1 (rev6 Section 20 interface) in torch.

Shared parameters for every unit: learned message function, GRU update and a
bilinear proposal scorer. Trained end to end through the step recurrence on
search-distillation labels (L2). Communication modes: on / off / shuffle."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import fabric as F


class TorchFabric(nn.Module):
    def __init__(self, H=64, library=(), seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.names = F.action_vocab(list(library))
        A = 1 + len(self.names) + 3 * len(F.SRCS)
        self.H = H
        self.msg = nn.Linear(H, H)
        self.cell = nn.GRUCell(F.OBS_W + H, H)
        self.W = nn.Linear(H, A, bias=False)

    # ---- forward over one task (both units, synchronous) ----
    def _run(self, obs, steps, comm, obs_sh=None):
        h = torch.zeros(len(F.SLOTS), self.H)
        hs_sh = torch.zeros(len(F.SLOTS), self.H)
        out = []
        for _ in range(steps):
            if comm == "off":
                m = torch.zeros_like(h)
            elif comm == "shuffle":
                m = self.msg(hs_sh.flip(0))
            else:
                m = self.msg(h.flip(0))           # each unit hears the other (fixed topology)
            h_new = self.cell(torch.cat([obs, m], 1), h)
            if comm == "shuffle":
                hs_sh = self.cell(torch.cat([obs_sh, self.msg(hs_sh.flip(0))], 1), hs_sh)
            h = h_new
            out.append(h)
        return out

    def _obs(self, task, mask):
        return torch.tensor(np.stack([F.observe(task, sl, mask) for sl in F.SLOTS]), dtype=torch.float32)

    # ---- Section 20 interface used by fabric.run_episode ----
    @torch.no_grad()
    def traj(self, task, steps, mask, comm, shuffle_task=None):
        obs_sh = self._obs(shuffle_task, mask) if shuffle_task is not None else None
        hs = self._run(self._obs(task, mask), steps, comm, obs_sh)
        return [{sl: h[i].numpy() for i, sl in enumerate(F.SLOTS)} for h in hs]

    @torch.no_grad()
    def score(self, X, h):
        return X @ self.W.weight.numpy() @ h


def train(data, *, H=64, epochs=60, lr=3e-3, steps=6, mask="own", comm="on", library=(), seed=0,
          batch=32):
    model = TorchFabric(H, library, seed)
    full = F.generate(set(F.SRCS), "__", library)
    X = torch.tensor(np.stack([F.enc_action(c, model.names) for c in full]), dtype=torch.float32)
    idx = {c: i for i, c in enumerate(full)}
    # group labels per task: (task, {slot: target index})
    by_task = {}
    for task, sl, act in data:
        ys = [idx[a] for a in act] if isinstance(act[0], tuple) else [idx[act]]   # set-valued labels
        by_task.setdefault(id(task), (task, {}))[1][sl] = ys
    items = list(by_task.values())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(items), generator=g).tolist()
        for b in range(0, len(items), batch):
            loss = 0.0
            for k in perm[b:b + batch]:
                task, labels = items[k]
                hs = model._run(model._obs(task, mask), steps, "off" if comm == "off" else "on")
                for h in hs:
                    logits = X @ model.W.weight @ h.T          # (A_full, units)
                    for sl, ys in labels.items():
                        lp = torch.log_softmax(logits[:, F.SLOTS.index(sl)], 0)
                        loss = loss - torch.logsumexp(lp[ys], 0)      # -log P(any accepted label)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model
