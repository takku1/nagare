"""Matched external baselines for RDM-01 (theory §8.1). Sized to RDM-01's effective parameter count (~2.6k).

GRU          standard gated recurrent network, one layer.
GDN          gated DeltaNet (Yang, Kautz & Hatamizadeh 2024): S_t = a_t S_{t-1} (I - b_t k_t k_t^T) + b_t v_t k_t^T,
             o_t = S_t q_t, with a width-4 causal convolution on the input projections (as in the original layer)
             and a small MLP readout of [o_t, x_t]. One layer by default; `layers` stacks them.

Both expose forward(x, return_state=False) -> logits over OUT, and state_reals() for state-size reporting.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GRUNet(nn.Module):
    def __init__(self, vocab, out, hidden=18):
        super().__init__()
        self.E = nn.Embedding(vocab, hidden)
        self.rnn = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, out)
        self.H = hidden

    def forward(self, x, return_state=False):
        h, hn = self.rnn(self.E(x))
        y = self.out(h[:, -1])
        return (y, hn) if return_state else y

    def effective_params(self):
        return sum(p.numel() for p in self.parameters())

    def state_reals(self):
        return self.H


class GDNLayer(nn.Module):
    def __init__(self, d_in, dk, *, retention_init=None, rank_one=False):
        super().__init__()
        self.qkv = nn.Linear(d_in, 3 * dk, bias=False)
        self.conv = nn.Conv1d(3 * dk, 3 * dk, 4, groups=3 * dk, padding=3)
        self.ab = nn.Linear(d_in, 2)
        if retention_init is not None:
            if not 0 < retention_init < 1:
                raise ValueError("retention_init must lie strictly between zero and one")
            with torch.no_grad():
                self.ab.weight[0].zero_()
                self.ab.bias[0].copy_(torch.logit(torch.tensor(retention_init)))
        self.dk = dk
        self.rank_one = rank_one

    def forward(self, x):
        B, T, _ = x.shape
        u = self.qkv(x).transpose(1, 2)
        u = F.silu(self.conv(u)[..., :T]).transpose(1, 2)
        q, k, v = u.split(self.dk, -1)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        ab = torch.sigmoid(self.ab(x))
        a, b = ab[..., 0:1, None], ab[..., 1:2, None]
        S = x.new_zeros(B, self.dk, self.dk)
        I = torch.eye(self.dk, device=x.device)
        outs = []
        for t in range(T):
            kt, vt = k[:, t], v[:, t]
            if self.rank_one:
                retained = a[:, t] * S
                prediction = torch.bmm(retained, kt[:, :, None]).squeeze(-1)
                S = retained + b[:, t] * (vt - prediction)[:, :, None] * kt[:, None, :]
            else:
                S = a[:, t] * (S @ (I - b[:, t] * kt[:, :, None] * kt[:, None, :])) + b[:, t] * vt[:, :, None] * kt[:, None, :]
            outs.append(torch.einsum("bij,bj->bi", S, q[:, t]))
        return torch.stack(outs, 1), S


class GDNNet(nn.Module):
    def __init__(self, vocab, out, d=16, dk=16, layers=1, mlp=32):
        super().__init__()
        self.E = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([GDNLayer(d, dk) for _ in range(layers)])
        self.proj = nn.ModuleList([nn.Linear(dk, d) for _ in range(layers - 1)])
        self.head = nn.Sequential(nn.Linear(dk + d, mlp), nn.GELU(), nn.Linear(mlp, out))
        self.dk, self.L = dk, layers

    def forward(self, x, return_state=False):
        h = self.E(x)
        e = h
        S = None
        for i, layer in enumerate(self.layers):
            o, S = layer(h)
            if i < self.L - 1:
                h = h + self.proj[i](o)
        y = self.head(torch.cat([o[:, -1], e[:, -1]], -1))
        return (y, S) if return_state else y

    def effective_params(self):
        return sum(p.numel() for p in self.parameters())

    def state_reals(self):
        return self.L * self.dk * self.dk


def build_baseline(kind, vocab, out, **kw):
    return {"GRU": GRUNet, "GDN": GDNNet}[kind](vocab, out, **kw)
