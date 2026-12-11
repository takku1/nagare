"""Rev13.1 development model: geometric fabric with phasor binding ("rotation as transformation").

Development variant, not part of any frozen run. Dynamics are the rev12 Stuart-Landau units with
learnable frequency (mu + i*omega - beta|z|^2) z + C z + write. Two geometric operators are added:

- bind-write: each input is written rotated by a learned angle of the preceding input,
  write_t = B[x_t] * exp(i * phi[x_{t-1}])  (phasor / FHRR-style binding, Plate 1995; Kanerva 2009)
- unbind-readout: the readout sees the state rotated back by the final input's angle,
  z * exp(-i * phi[x_T]), alongside the plain state.

So "the value written after key k" is read out by rotating back with k, and "symbol s, operator o"
becomes s rotated by o. Optional K input-free steps after the last input (latent rehearsal).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fn
from torch import nn


class GeoNet(nn.Module):
    def __init__(self, vocab, out, units, dt=0.1, substeps=2, bind=True, unbind=True, think=0,
                 learn_omega=True):
        super().__init__()
        N = units
        self.vocab, self.N, self.dt, self.K, self.think = vocab, N, dt, substeps, think
        self.bind, self.unbind = bind, unbind
        self.mu = nn.Parameter(torch.zeros(N))
        self.omega = nn.Parameter(torch.empty(N).uniform_(0.5, 3.0), requires_grad=learn_omega)
        self.beta_raw = nn.Parameter(torch.full((N,), 0.5413))
        self.C_re = nn.Parameter(torch.randn(N, N) * 0.5 / math.sqrt(N))
        self.C_im = nn.Parameter(torch.randn(N, N) * 0.5 / math.sqrt(N))
        self.B_re = nn.Parameter(torch.randn(vocab, N))
        self.B_im = nn.Parameter(torch.randn(vocab, N))
        self.phi = nn.Parameter(torch.rand(vocab, N) * 2 * math.pi)
        self.out = nn.Linear(2 * N * (2 if unbind else 1), out)
        self.max_abs = 0.0

    def step(self, re, im, ure, uim, beta, Cr, Ci):
        for _ in range(self.K):
            g = self.mu - beta * (re * re + im * im)
            lre, lim = g * re - self.omega * im, g * im + self.omega * re
            cre, cim = re @ Cr.T - im @ Ci.T, re @ Ci.T + im @ Cr.T
            re, im = re + self.dt * (lre + cre + ure), im + self.dt * (lim + cim + uim)
        return re, im

    def rollout(self, x, intervene=None, at=None):
        from .models_full import apply_intervention
        Bsz, T = x.shape
        re = torch.zeros(Bsz, self.N); im = torch.zeros_like(re)
        beta, Cr, Ci = Fn.softplus(self.beta_raw), self.C_re, self.C_im
        mx = 0.0
        for t in range(T):
            ure, uim = self.B_re[x[:, t]], self.B_im[x[:, t]]
            if self.bind and t > 0:
                a = self.phi[x[:, t - 1]]
                c, s = torch.cos(a), torch.sin(a)
                ure, uim = ure * c - uim * s, ure * s + uim * c
            re, im = self.step(re, im, ure, uim, beta, Cr, Ci)
            if intervene is not None and t == at:
                re, im = apply_intervention(intervene, re, im)
            mx = max(mx, float(torch.sqrt(re * re + im * im).max().detach()))
        zero = torch.zeros_like(re)
        for _ in range(self.think):
            re, im = self.step(re, im, zero, zero, beta, Cr, Ci)
        self.max_abs = mx
        self.last_state = (re.detach(), im.detach())
        return re, im

    def forward(self, x, intervene=None, at=None):
        re, im = self.rollout(x, intervene, at)
        feats = [re, im]
        if self.unbind:
            a = -self.phi[x[:, -1]]
            c, s = torch.cos(a), torch.sin(a)
            feats += [re * c - im * s, re * s + im * c]
        return self.out(torch.cat(feats, -1))
