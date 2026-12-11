"""Rev7 fabric encoders and central baselines (Section 20 interface).

TokenFabric (E2, relational/factorized): each unit holds a set of typed tokens
(field embedding + value embedding) for what it observes. Communication sends the
other unit's tokens through a learned map (a set of message vectors). A proposal
is scored per component (operation, argument 1, argument 2): a slot-conditioned
query attends over the token set and a head scores that component's values.
Generic: no task-specific rules; field types are the Section 21 typed encoding.

CentralMLP (C1): one model sees the union observation and emits per-slot scores.
Central relational (C2): TokenFabric with mask='full', comm='off'.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import fabric as F

FIELDS = ["op1", "op2", "a", "b", "c"]
VALS = F.OPN + F.INPUTS
SEE = {"own": {"t0": {"op1", "a", "b"}, "out": {"op2", "c"}},
       "split": {"t0": {"a", "b", "op2"}, "out": {"c", "op1"}},
       "full": {"t0": set(FIELDS), "out": set(FIELDS)}}


def tokens(task, slot, mask):
    out = []
    for f in FIELDS:
        if f in SEE[mask][slot]:
            v = getattr(task, f)
            out.append((FIELDS.index(f), VALS.index(v)))
    return out


class _Base(nn.Module):
    def _wvec(self, task, mask, comm, shuffle_task=None):
        raise NotImplementedError

    @torch.no_grad()
    def traj(self, task, steps, mask, comm, shuffle_task=None):
        w = self._wvec(task, mask, comm, shuffle_task)
        d = {sl: w[i].numpy() for i, sl in enumerate(F.SLOTS)}
        return [d] * steps                       # static observations -> static scores

    def score(self, X, w):
        return X @ w

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class TokenFabric(_Base):
    def __init__(self, d=32, library=(), seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.names = F.action_vocab(list(library))
        self.d = d
        self.ef = nn.Embedding(len(FIELDS), d)
        self.ev = nn.Embedding(len(VALS), d)
        self.es = nn.Embedding(len(F.SLOTS), d)
        self.msg = nn.Linear(d, d)
        self.q = nn.Parameter(torch.randn(4, d) * 0.3)
        self.K = nn.Linear(d, d, bias=False)
        self.V = nn.Linear(d, d, bias=False)
        self.h_op = nn.Linear(2 * d, len(self.names))
        self.h_a1 = nn.Linear(2 * d, len(F.SRCS))
        self.h_a2 = nn.Linear(2 * d, len(F.SRCS))
        self.h_a3 = nn.Linear(2 * d, len(F.SRCS))      # third argument (library procedures)
        self.abst = nn.Parameter(torch.zeros(len(F.SLOTS)))

    def _emb(self, toks):
        if not toks:
            return torch.zeros(0, self.d)
        f = torch.tensor([t[0] for t in toks]); v = torch.tensor([t[1] for t in toks])
        return self.ef(f) + self.ev(v)

    def _wvec(self, task, mask, comm, shuffle_task=None):
        rows = []
        for i, sl in enumerate(F.SLOTS):
            other = F.SLOTS[1 - i]
            T = self._emb(tokens(task, sl, mask))
            if comm == "on":
                T = torch.cat([T, self.msg(self._emb(tokens(task, other, mask)))])
            elif comm == "shuffle":
                T = torch.cat([T, self.msg(self._emb(tokens(shuffle_task, other, mask)))])
            s = self.es(torch.tensor(i))
            parts = []
            for j, head in enumerate((self.h_op, self.h_a1, self.h_a2, self.h_a3)):
                qj = self.q[j] + s
                if len(T):
                    att = torch.softmax(self.K(T) @ qj / self.d ** 0.5, 0)
                    ctx = att @ self.V(T)
                else:
                    ctx = torch.zeros(self.d)               # empty neighbourhood
                parts.append(head(torch.cat([ctx, s])))
            rows.append(torch.cat([self.abst[i:i + 1]] + parts))
        return torch.stack(rows)


class CentralMLP(_Base):
    """C1: union observation -> shared trunk -> per-slot heads (no descriptor trick)."""

    def __init__(self, H=128, library=(), seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.names = F.action_vocab(list(library))
        A = 1 + len(self.names) + 3 * len(F.SRCS)
        W = 2 * len(F.OPN) + 3 * len(F.INPUTS)
        self.trunk = nn.Sequential(nn.Linear(W, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(H, A) for _ in F.SLOTS])

    def _wvec(self, task, mask, comm, shuffle_task=None):
        x = torch.tensor(F.observe(task, "t0", "full")[:2 * len(F.OPN) + 3 * len(F.INPUTS)], dtype=torch.float32)
        h = self.trunk(x)
        return torch.stack([hd(h) for hd in self.heads])


def train(model, data, *, mask, comm, epochs=80, lr=3e-3, batch=32, seed=0):
    full = F.generate(set(F.SRCS), "__", [])
    X = torch.tensor(np.stack([F.enc_action(c, model.names) for c in full]), dtype=torch.float32)
    idx = {c: i for i, c in enumerate(full)}
    by = {}
    for task, sl, act in data:
        ys = [idx[a] for a in act] if isinstance(act[0], tuple) else [idx[act]]
        by.setdefault(id(task), (task, {}))[1][sl] = ys
    items = list(by.values())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(items), generator=g).tolist()
        for b in range(0, len(items), batch):
            loss = 0.0
            for k in perm[b:b + batch]:
                task, labels = items[k]
                W = model._wvec(task, mask, comm)
                for sl, ys in labels.items():
                    lp = torch.log_softmax(X @ W[F.SLOTS.index(sl)], 0)
                    loss = loss - torch.logsumexp(lp[ys], 0)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model
