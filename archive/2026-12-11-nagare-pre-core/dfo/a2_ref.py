"""D0-A: an independent reimplementation of the native A2 transition (nagare/rdm/medium.py, arm "A2").

Written from the native law, not imported from it; it reads only a native state_dict. Native A2 facts this mirrors:
    ring graph, degree 8 (unit i receives from i±1..i±4), no self-edge
    d = E[token] (token >= vocab -> zero drive); one input-free "think" step after the last token
    z' = tanh(a*z + ((W+S)∘A) z + d + b)            (no modulators: gate="none", homeostatic gain = 1)
    eps = d - ((W+S)∘A) z                             (from S_t, z_t before any write)
    S' = sigmoid(lam_raw)_i * S + softplus(eta_raw) * eps_i z_j / (1 + sum_{k in N(i)} z_k^2)   on edges only
    logits = out(z_final)
The edge-list arithmetic differs from the native dense einsum, so parity is checked to FP32 tolerance, not bitwise.
"""
from __future__ import annotations

import torch
from torch import nn


def ring_edges(N: int, degree: int = 8):
    rows = []
    for i in range(N):
        for k in range(1, degree // 2 + 1):
            rows += [(i, (i + k) % N), (i, (i - k) % N)]
    e = torch.tensor(sorted(set(rows)))
    return e[:, 0], e[:, 1]


class A2Ref(nn.Module):
    def __init__(self, sd: dict, think: int = 1):
        super().__init__()
        self.E = sd["E"].clone()
        self.N = self.E.shape[1]
        self.recv, self.send = ring_edges(self.N)
        self.W = nn.Parameter(sd["W"][self.recv, self.send].clone())       # only live edges
        self.a = nn.Parameter(sd["a"].clone()); self.b = nn.Parameter(sd["b"].clone())
        self.lam_raw = nn.Parameter(sd["lam_raw"].clone()); self.eta_raw = nn.Parameter(sd["eta_raw"].clone())
        self.Ew = nn.Parameter(self.E)
        self.out = nn.Linear(self.N, sd["out.weight"].shape[0])
        with torch.no_grad():
            self.out.weight.copy_(sd["out.weight"]); self.out.bias.copy_(sd["out.bias"])
        self.think = think

    def _rows(self, v):
        return torch.zeros(v.shape[0], self.N, dtype=v.dtype).index_add(1, self.recv, v)

    def step(self, z, S, d):
        M = self.W + S
        zj = z[:, self.send]
        pred = self._rows(M * zj)
        z1 = torch.tanh(self.a * z + pred + d + self.b)
        eps = d - pred
        eta = nn.functional.softplus(self.eta_raw)
        norm = 1.0 + self._rows(zj * zj)
        S1 = torch.sigmoid(self.lam_raw)[self.recv] * S + (eta * eps / norm)[:, self.recv] * zj
        return z1, S1

    def forward(self, x, return_states=False):
        B, T = x.shape
        V = self.Ew.shape[0]
        z, S = torch.zeros(B, self.N), torch.zeros(B, len(self.recv))
        states = []
        for t in range(T + self.think):
            if t < T:
                xt = x[:, t]
                d = self.Ew[xt.clamp(max=V - 1)] * (xt < V).unsqueeze(1).to(z.dtype)
            else:
                d = torch.zeros(B, self.N)
            z, S = self.step(z, S, d)
            states.append((z, S))
        y = self.out(z)
        return (y, states) if return_states else y
