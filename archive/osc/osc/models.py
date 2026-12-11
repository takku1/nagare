"""Revision 12 models (spec Section 6). A: GRU. B-F: coupled Stuart-Landau oscillators.

Oscillator state z in C^N is kept as two real tensors (re, im). One input symbol drives K Euler
substeps of
    dz = (mu + i*omega - beta*|z|^2) * z + C z + B u
with learned mu, omega, beta = softplus(beta_raw) >= 0, complex coupling C and complex input B.
linear=True fixes beta = 0 (model B). sparse_k keeps each unit's top-k couplings by magnitude
(model F). Readout: 'activation' [re, im] at the last substep, 'spectral' per-unit DFT magnitudes over
the last W substeps, or 'combined'.

``forward(x, intervene=None, at=None)`` applies an intervention to z once, after input position
``at``: 'phase' rotates each unit by an independent random angle (amplitude kept), 'amplitude' scales
each amplitude by U[0.5, 1.5] (phase kept). Stability monitors: ``self.max_abs`` (max |z| seen) and
``self.substeps_run`` (compute charged, Section 3).
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as Fn


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


class GRUModel(nn.Module):
    kind = "A"

    def __init__(self, vocab, out, hidden):
        super().__init__()
        self.vocab = vocab
        self.gru = nn.GRU(vocab, hidden, batch_first=True)
        self.out = nn.Linear(hidden, out)
        self.max_abs = 0.0
        self.substeps_run = 0

    def forward(self, x, intervene=None, at=None):
        if intervene is not None:
            raise ValueError("interventions are defined for oscillator models only")
        h, _ = self.gru(Fn.one_hot(x, self.vocab).float())
        self.substeps_run = x.shape[1]
        return self.out(h[:, -1])


class OscModel(nn.Module):
    def __init__(self, vocab, out, units, *, dt=0.1, substeps=2, linear=False, readout="activation",
                 window=8, sparse_k=None):
        super().__init__()
        self.vocab, self.N, self.dt, self.K = vocab, units, dt, substeps
        self.linear, self.readout, self.W, self.sparse_k = linear, readout, window, sparse_k
        N = units
        g = 0.5 / math.sqrt(N)
        self.mu = nn.Parameter(torch.zeros(N))
        self.omega = nn.Parameter(torch.empty(N).uniform_(0.5, 3.0))
        self.beta_raw = None if linear else nn.Parameter(torch.full((N,), 0.5413))  # softplus -> 1.0
        self.C_re = nn.Parameter(torch.randn(N, N) * g)
        self.C_im = nn.Parameter(torch.randn(N, N) * g)
        self.B_re = nn.Parameter(torch.randn(vocab, N) / math.sqrt(vocab))
        self.B_im = nn.Parameter(torch.randn(vocab, N) / math.sqrt(vocab))
        feat = {"activation": 2 * N, "spectral": window * N, "combined": 2 * N + window * N}[readout]
        self.out = nn.Linear(feat, out)
        self.max_abs = 0.0
        self.substeps_run = 0

    def _coupling(self):
        Cr, Ci = self.C_re, self.C_im
        if self.sparse_k:
            mag = Cr ** 2 + Ci ** 2
            idx = mag.topk(self.sparse_k, dim=1).indices
            mask = torch.zeros_like(mag).scatter_(1, idx, 1.0)
            Cr, Ci = Cr * mask, Ci * mask
        return Cr, Ci

    def forward(self, x, intervene=None, at=None):
        Bsz, T = x.shape
        re = x.new_zeros(Bsz, self.N, dtype=torch.float32)
        im = torch.zeros_like(re)
        Cr, Ci = self._coupling()
        beta = 0.0 if self.linear else Fn.softplus(self.beta_raw)
        hist_re, hist_im = [], []
        mx = 0.0
        for t in range(T):
            ure, uim = self.B_re[x[:, t]], self.B_im[x[:, t]]
            for _ in range(self.K):
                r2 = re * re + im * im
                g = self.mu - beta * r2
                # (g + i omega) z
                lre = g * re - self.omega * im
                lim = g * im + self.omega * re
                # C z, with C = Cr + i Ci acting on rows: (z @ C^T)
                cre = re @ Cr.T - im @ Ci.T
                cim = re @ Ci.T + im @ Cr.T
                re = re + self.dt * (lre + cre + ure)
                im = im + self.dt * (lim + cim + uim)
                hist_re.append(re); hist_im.append(im)
            if intervene is not None and t == at:
                if intervene == "phase":
                    th = torch.rand_like(re) * 2 * math.pi
                    c, s = torch.cos(th), torch.sin(th)
                    re, im = re * c - im * s, re * s + im * c
                elif intervene == "amplitude":
                    f = 0.5 + torch.rand_like(re)
                    re, im = re * f, im * f
                else:
                    raise ValueError(intervene)
            mx = max(mx, float((re * re + im * im).max().detach().sqrt()))
        self.max_abs = mx
        self.substeps_run = T * self.K
        feats = []
        if self.readout in ("activation", "combined"):
            feats += [re, im]
        if self.readout in ("spectral", "combined"):
            zr = torch.stack(hist_re[-self.W:], -1); zi = torch.stack(hist_im[-self.W:], -1)
            spec = torch.fft.fft(torch.complex(zr, zi), dim=-1).abs()      # (B, N, W)
            feats.append(spec.reshape(Bsz, -1))
        return self.out(torch.cat(feats, -1))


def build(kind, vocab, out, size, cfg):
    o = cfg["oscillator"]
    common = dict(dt=o["dt"], substeps=o["substeps"], window=o["spectral_window"])
    if kind == "A":
        return GRUModel(vocab, out, size)
    if kind == "B":
        return OscModel(vocab, out, size, linear=True, **common)
    if kind == "C":
        return OscModel(vocab, out, size, **common)
    if kind == "D":
        return OscModel(vocab, out, size, readout="spectral", **common)
    if kind == "E":
        return OscModel(vocab, out, size, readout="combined", **common)
    if kind == "F":
        return OscModel(vocab, out, size, readout="combined", sparse_k=o["sparse_k"], **common)
    raise ValueError(kind)


def matched_size(kind, vocab, out, target, cfg, lo=4, hi=400):
    """Integer size whose parameter count is closest to target."""
    best = min(range(lo, hi), key=lambda s: abs(n_params(build(kind, vocab, out, s, cfg)) - target))
    return best, n_params(build(kind, vocab, out, best, cfg))
