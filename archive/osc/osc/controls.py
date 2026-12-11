"""Conventional memory baselines and geometric variants for the geometry experiment
(experiments/preregistration_geometry.json).

Conventional: IRNN (ReLU, identity recurrence), ORNN (tanh, orthogonal recurrence), LRU (complex
diagonal linear recurrence, Orvieto et al. 2023 style, with stable exponential parameterization and
input normalization). Geometric variants of the rev12 oscillator (via models_full.OscFull):
Hq (relational-only readout), N (unit-modulus states), Fz (frozen random coupling).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fn
from torch import nn

from . import models_full as MF
from .models import n_params


class RNNBase(nn.Module):
    def __init__(self, vocab, out, hidden, kind):
        super().__init__()
        self.vocab, self.kind = vocab, kind
        self.rnn = nn.RNN(vocab, hidden, nonlinearity="relu" if kind == "IRNN" else "tanh", batch_first=True)
        with torch.no_grad():
            if kind == "IRNN":
                self.rnn.weight_hh_l0.copy_(torch.eye(hidden))
                self.rnn.bias_hh_l0.zero_(); self.rnn.bias_ih_l0.zero_()
            else:
                nn.init.orthogonal_(self.rnn.weight_hh_l0)
        self.out = nn.Linear(hidden, out)

    def forward(self, x, intervene=None, at=None):
        if intervene is not None:
            raise ValueError("interventions are defined for complex-state models only")
        h, _ = self.rnn(Fn.one_hot(x, self.vocab).float())
        return self.out(h[:, -1])


class LRU(nn.Module):
    """h_t = lambda * h_{t-1} + gamma * (B u_t), lambda = exp(-exp(nu) + i*theta), complex diagonal."""

    def __init__(self, vocab, out, hidden, r_min=0.9, r_max=0.999, max_phase=math.pi / 10):
        super().__init__()
        self.vocab, self.N = vocab, hidden
        u1, u2 = torch.rand(hidden), torch.rand(hidden)
        self.nu = nn.Parameter(torch.log(-0.5 * torch.log(u1 * (r_max ** 2 - r_min ** 2) + r_min ** 2)))
        self.theta = nn.Parameter(max_phase * u2)
        self.B_re = nn.Parameter(torch.randn(vocab, hidden) / math.sqrt(2 * vocab))
        self.B_im = nn.Parameter(torch.randn(vocab, hidden) / math.sqrt(2 * vocab))
        self.out = nn.Linear(2 * hidden, out)

    def forward(self, x, intervene=None, at=None):
        if intervene is not None:
            raise ValueError("interventions are not applied to the LRU baseline")
        mod = torch.exp(-torch.exp(self.nu))
        lr, li = mod * torch.cos(self.theta), mod * torch.sin(self.theta)
        gamma = torch.sqrt(1 - mod ** 2)
        re = torch.zeros(x.shape[0], self.N); im = torch.zeros_like(re)
        for t in range(x.shape[1]):
            ur, ui = gamma * self.B_re[x[:, t]], gamma * self.B_im[x[:, t]]
            re, im = lr * re - li * im + ur, lr * im + li * re + ui
        return self.out(torch.cat([re, im], -1))


class OscNorm(MF.OscFull):
    """States renormalized to unit modulus after every substep: only direction can carry information."""

    def rollout(self, x, intervene=None, at=None):
        # Same dynamics as OscFull with a projection onto the unit circle after each substep.
        Bsz, T = x.shape
        re = torch.zeros(Bsz, self.N); im = torch.zeros_like(re)
        Cr, Ci = self._coupling()
        beta = Fn.softplus(self.beta_raw)
        hr, hi, mx = [], [], 0.0
        for t in range(T):
            ure, uim = self.B_re[x[:, t]], self.B_im[x[:, t]]
            for _ in range(self.K):
                g = self.mu - beta * (re * re + im * im)
                lre, lim = g * re - self.omega * im, g * im + self.omega * re
                cre, cim = re @ Cr.T - im @ Ci.T, re @ Ci.T + im @ Cr.T
                re, im = re + self.dt * (lre + cre + ure), im + self.dt * (lim + cim + uim)
                r = torch.sqrt(re * re + im * im + 1e-8)
                re, im = re / r, im / r
                hr.append(re); hi.append(im)
            if intervene is not None and t == at:
                re, im = MF.apply_intervention(intervene, re, im)
            mx = max(mx, float(torch.sqrt(re * re + im * im).max().detach()))
        self.max_abs, self.substeps_run = mx, T * self.K
        self.last_state = (re.detach(), im.detach())
        return re, im, hr, hi


def build(kind, vocab, out, size, cfg):
    o = cfg["oscillator"]
    if kind.startswith("GX"):
        from .geo2 import GeoNet
        if kind == "GX":
            return GeoNet(vocab, out, size)
        if kind == "GXnb":                       # ablation: no bind-write
            return GeoNet(vocab, out, size, bind=False)
        if kind == "GXnu":                       # ablation: no unbind-readout
            return GeoNet(vocab, out, size, unbind=False)
        if kind == "GX0":                        # ablation: omega = 0, frozen
            m = GeoNet(vocab, out, size, learn_omega=False)
            with torch.no_grad():
                m.omega.zero_()
            return m
        raise ValueError(kind)
    kw = dict(dt=o["dt"], substeps=o["substeps"], window=o["spectral_window"])
    if kind in ("IRNN", "ORNN"):
        return RNNBase(vocab, out, size, kind)
    if kind == "LRU":
        return LRU(vocab, out, size)
    if kind == "Hq":
        return MF.OscFull(vocab, out, size, readout="edges_only", edges_k=o["sparse_k"], **kw)
    if kind == "N":
        return OscNorm(vocab, out, size, readout="act", **kw)
    if kind == "Fz":
        m = MF.OscFull(vocab, out, size, readout="act", **kw)
        m.C_re.requires_grad_(False); m.C_im.requires_grad_(False)
        return m
    return MF.build(kind, vocab, out, size, cfg)


def matched_size(kind, vocab, out, target, cfg, lo=4, hi=400):
    best = min(range(lo, hi), key=lambda s: abs(n_params(build(kind, vocab, out, s, cfg)) - target))
    return best, n_params(build(kind, vocab, out, best, cfg))
