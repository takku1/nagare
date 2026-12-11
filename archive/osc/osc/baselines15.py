"""Rev15 model registry and controls (uca-tests/unified-computational-architecture-rev15.md, §9).

Every model is matched to TARGET = 7,256 parameters within 15% unless a size is given explicitly
(capacity sweeps, §8.7)."""
from __future__ import annotations

import math

import torch
from torch import nn

from .baselines14 import GRUNet, n_params
from .fabric15 import Fabric15, RealBil15

TARGET = 7256

GX = {
    # reference (rev14.1 = rev14 + query register, b_c = -1) and gate modes
    "GX15": {},                                            # G0 token gate (rev15 ablation; registry name kept for row continuity)
    "GX15s": {"gate": "state"},                            # G1 state-conditioned gate (rev15 default)
    "GX15r": {"gate": "rel"},
    "GX15s_a1": {"gate": "state", "gate_bias": 1.0},      # context-gate saturation test (review: b_a = +4 is saturated)
    "GX15s_a0": {"gate": "state", "gate_bias": 0.0},
    # T-LIMIT development arms
    "GX15sa": {"gate": "state", "act": True},              # (i) token action on the query register
    "GX15s4": {"gate": "state", "act": "so4"},             # (iii) non-commuting SO(4) block action
    "GX15s4q": {"gate": "state", "act": "so4q"},           # same family, closed quaternion form (rev16 default SO(4))
    "GX15ra": {"gate": "rel", "act": True},
    "GX15s3": {"gate": "state", "q_bias": -3.0},           # (ii) stronger preservation bias
    "GX15sa3": {"gate": "state", "act": True, "q_bias": -3.0},                              # G2 relational gate
    # ablations of the reference
    "GX15nq": {"query": "last"},                           # no query register (rev14)
    "GX15nc": {"couple": "none"},                          # A-COUP: independent units
    "GX15fz": {"freeze_fabric": True},                     # A-FROZ: frozen random fabric, learned interfaces
    "GX15w0": {"omega_zero": True},                        # A-OMEGA
    # matched-prior controls
    "BIL15": {"bind": "bilinear"},                         # C-BIL: bilinear write + same query register
    "FHRR15": {"bind": "prev", "dynamics": "sum"},         # C-FHRR: no recurrent dynamics
}


class BindGRU(nn.Module):
    """C-BGRU (§9): GRU core given the same binding write and query operators as GX, in real form."""

    def __init__(self, vocab, out, hidden, q_bias=-1.0):
        super().__init__()
        H = hidden
        self.B = nn.Parameter(torch.randn(vocab, H) * 0.5)
        self.W = nn.Parameter(torch.randn(vocab, H).sign())
        self.U = nn.Parameter(torch.randn(vocab, H).sign())
        self.u_c = nn.Parameter(torch.zeros(H))
        self.b_c = nn.Parameter(torch.tensor(float(q_bias)))
        self.cell = nn.GRUCell(vocab + H, H)
        self.vocab = vocab
        self.out = nn.Linear(4 * H, out)
        self.stats = {}

    def forward(self, x, **_):
        Bsz, T = x.shape
        H = self.B.shape[1]
        h, q = torch.zeros(Bsz, H), torch.zeros(Bsz, H)
        eye = torch.eye(self.vocab)
        for t in range(T):
            b = self.B[x[:, t]]
            w = b * self.W[x[:, t - 1]] if t > 0 else b
            c = torch.sigmoid(b @ self.u_c + self.b_c).unsqueeze(-1)
            q = (1 - c) * q + c * self.U[x[:, t]]
            h = self.cell(torch.cat([eye[x[:, t]], w], -1), h)
        u = self.U[x[:, -1]]
        qn = q / torch.sqrt(q * q + 0.01)
        return self.out(torch.cat([h, h * u, h * qn, h * qn * u], -1))


class TinyTransformer(nn.Module):
    """C-TF (§9): one-layer causal transformer, sinusoidal positions (no position parameters), last-token readout."""

    def __init__(self, vocab, out, d):
        super().__init__()
        d = max(4, d - d % 4)
        self.d = d
        self.emb = nn.Embedding(vocab, d)
        self.layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=0.0, batch_first=True,
                                                norm_first=True)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, out)
        self.stats = {}

    def forward(self, x, **_):
        T = x.shape[1]
        pos = torch.arange(T).unsqueeze(1)
        i = torch.arange(0, self.d, 2)
        ang = pos / (10000 ** (i / self.d))
        pe = torch.zeros(T, self.d)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
        mask = torch.triu(torch.full((T, T), float("-inf")), 1)
        h = self.layer(self.emb(x) + pe, src_mask=mask)
        return self.out(self.norm(h[:, -1]))


def build(kind, vocab, out, size, **over):
    if kind in GX:
        return Fabric15(vocab, out, size, **{**GX[kind], **over})
    if kind == "RBIL15":
        return RealBil15(vocab, out, size, **over)
    if kind == "RBIL15a":
        return RealBil15(vocab, out, size, act=True, **over)
    if kind == "RBIL15r":
        return RealBil15(vocab, out, size, act="rot", **over)
    if kind == "BGRU15":
        return BindGRU(vocab, out, size)
    if kind == "TF15":
        return TinyTransformer(vocab, out, size)
    if kind == "GRU":
        return GRUNet(vocab, out, size)
    if kind == "MulGRU":
        return GRUNet(vocab, out, size, mode="mul")
    from .baselines14 import build as build14
    return build14(kind, vocab, out, size, **over)


def matched_size(kind, vocab, out, target=TARGET, lo=4, hi=300):
    best = min(range(lo, hi), key=lambda s: abs(n_params(build(kind, vocab, out, s)) - target))
    n = n_params(build(kind, vocab, out, best))
    assert abs(n - target) / target <= 0.15, (kind, best, n)
    return best, n


__all__ = ["GX", "TARGET", "build", "matched_size", "n_params"]
_ = math
