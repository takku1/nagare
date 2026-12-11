"""Rev14 baselines and matched-prior controls (§15), plus parameter matching to the 7,256 target (§22).

GRU      default GRU, one-hot input
ChronoGRU GRU with chrono-initialized update-gate bias (Tallec & Ollivier 2018)
BigramGRU GRU fed the one-hot bigram (x_{t-1}, x_t)            -- matched prior
MulGRU   GRU fed x_t and the multiplicative bigram E[x_t]*E'[x_{t-1}] -- matched prior
IRNN, ORNN, LRU: from controls.py. GX14 variants: fabric14.Fabric14.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fn
from torch import nn

from .fabric14 import Fabric14

TARGET = 7256


def n_params(m):
    return sum(p.numel() for p in m.parameters())


class GRUNet(nn.Module):
    def __init__(self, vocab, out, hidden, mode="plain", chrono_T=None, emb=16):
        super().__init__()
        self.vocab, self.mode = vocab, mode
        d = {"plain": vocab, "bigram": 2 * vocab, "mul": vocab + emb}[mode]
        if mode == "mul":
            self.E1, self.E2 = nn.Embedding(vocab, emb), nn.Embedding(vocab, emb)
        self.gru = nn.GRU(d, hidden, batch_first=True)
        if chrono_T:   # PyTorch gate order r, z, n; h' = (1-z) n + z h, so a large z bias remembers
            H = hidden
            with torch.no_grad():
                b = torch.log(torch.empty(H).uniform_(1, chrono_T - 1))
                self.gru.bias_ih_l0[H:2 * H] = b
                self.gru.bias_hh_l0[H:2 * H] = 0
        self.out = nn.Linear(hidden, out)
        self.stats = {}

    def forward(self, x, **_):
        oh = Fn.one_hot(x, self.vocab).float()
        prev = torch.cat([torch.full_like(x[:, :1], -1), x[:, :-1]], 1)
        if self.mode == "bigram":
            ph = Fn.one_hot(prev.clamp(min=0), self.vocab).float() * (prev >= 0).unsqueeze(-1)
            inp = torch.cat([oh, ph], -1)
        elif self.mode == "mul":
            pe = self.E2(prev.clamp(min=0)) * (prev >= 0).unsqueeze(-1)
            inp = torch.cat([oh, self.E1(x) * pe], -1)
        else:
            inp = oh
        h, _ = self.gru(inp)
        return self.out(h[:, -1])


GX_VARIANTS = {
    "GX14": {},
    "GX14q": {"query": "register"},
    "GX14q0": {"query": "register", "q_bias": 0.0},
    "GX14qm1": {"query": "register", "q_bias": -1.0},
    "GX14qm2": {"query": "register", "q_bias": -2.0},
    "GX14q1": {"query": "register", "q_bias": 1.0},
    "GX14q2": {"query": "register", "q_bias": 2.0},
    "GX14qprev": {"query": "register", "bind": "prev"},                                         # rev14 default: exact, 0.2, register, unbind
    "GX14prev": {"bind": "prev"},                       # a = 1 (rev13.1 prior) on the rev14 primitive
    "GX14nb": {"bind": "none"},
    "GX14nu": {"unbind": False},
    "GX14bil": {"bind": "bilinear"},                    # matched-prior control: bilinear write
    "GX14w0": {"omega_zero": True},
    "GX14N": {"unit_modulus": True},
    # §4.5 cells
    "EU05": {"integrator": "euler", "c_scale": 0.5, "bind": "prev"},
    "EU05w0": {"integrator": "euler", "c_scale": 0.5, "bind": "prev", "omega_zero": True},
    "EU02": {"integrator": "euler", "c_scale": 0.2, "bind": "prev"},
    "EU02w0": {"integrator": "euler", "c_scale": 0.2, "bind": "prev", "omega_zero": True},
    "EX05": {"c_scale": 0.5, "bind": "prev"},
    "EX05w0": {"c_scale": 0.5, "bind": "prev", "omega_zero": True},
    "EX02": {"bind": "prev"},
    "EX02w0": {"bind": "prev", "omega_zero": True},
}


def build(kind, vocab, out, size, **over):
    if kind in GX_VARIANTS:
        return Fabric14(vocab, out, size, **{**GX_VARIANTS[kind], **over})
    if kind == "GRU":
        return GRUNet(vocab, out, size)
    if kind == "ChronoGRU":
        return GRUNet(vocab, out, size, chrono_T=over.get("chrono_T", 130))
    if kind == "BigramGRU":
        return GRUNet(vocab, out, size, mode="bigram")
    if kind == "MulGRU":
        return GRUNet(vocab, out, size, mode="mul")
    from . import controls as Ct
    import json
    from pathlib import Path
    cfg = json.loads((Path(__file__).resolve().parents[1] / "experiments" / "preregistration_smoke.json").read_text())
    return Ct.build(kind, vocab, out, size, cfg)


def matched_size(kind, vocab, out, target=TARGET, lo=4, hi=300):
    best = min(range(lo, hi), key=lambda s: abs(n_params(build(kind, vocab, out, s)) - target))
    n = n_params(build(kind, vocab, out, best))
    assert abs(n - target) / target <= 0.15, (kind, best, n)
    return best, n
