"""Full-study readouts (rev12 Sections 3 and 8). Kept apart from models.py so the frozen smoke test's
code hash is unchanged.

G: nonlinear oscillators, activation + complex DFT (real and imaginary parts over the last W substeps):
   keeps frequency content and phase.
Cf: model C (activation readout) on this rollout, so every intervention applies to it.
R: control with rotation removed, omega = 0 and frozen (rev12.5 Section 0.1).
Interventions (rev12.5 Section 18): phase (per unit), amplitude, global (common angle), reset (state zeroed).
H: nonlinear oscillators, activation + edge products Q_ij = z_i conj(z_j) on each unit's top-k coupling
   edges by |C|: amplitude-weighted relative phase, no wrapping, cost linear in edges.

``rollout`` repeats OscModel's dynamics exactly (tests/test_models_full.py checks equality), and returns
the final state and the substep history so any readout can be computed from one rollout.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fn

from .models import OscModel, build as build_smoke


def apply_intervention(kind, re, im):
    """phase: independent random angle per unit; amplitude: x U[0.5, 1.5] per unit; global: one common
    angle per sequence (relative phases kept); reset: state zeroed."""
    if kind == "phase":
        th = torch.rand_like(re) * 2 * math.pi
    elif kind == "global":
        th = torch.rand(re.shape[0], 1) * 2 * math.pi
    elif kind == "amplitude":
        f = 0.5 + torch.rand_like(re)
        return re * f, im * f
    elif kind == "reset":
        return torch.zeros_like(re), torch.zeros_like(im)
    else:
        raise ValueError(kind)
    c, s = torch.cos(th), torch.sin(th)
    return re * c - im * s, re * s + im * c


class OscFull(OscModel):
    def __init__(self, vocab, out, units, *, readout, edges_k=8, **kw):
        super().__init__(vocab, out, units, readout="activation", **kw)
        self.full_readout, self.edges_k = readout, edges_k
        N, W = units, self.W
        feat = {"act": 2 * N, "cdft": 2 * N + 2 * W * N, "edges": 2 * N + 2 * N * edges_k,
                "edges_only": 2 * N * edges_k}[readout]
        self.out = torch.nn.Linear(feat, out)

    def rollout(self, x, intervene=None, at=None):
        Bsz, T = x.shape
        re = torch.zeros(Bsz, self.N)
        im = torch.zeros_like(re)
        Cr, Ci = self._coupling()
        beta = 0.0 if self.linear else Fn.softplus(self.beta_raw)
        hr, hi, mx = [], [], 0.0
        for t in range(T):
            ure, uim = self.B_re[x[:, t]], self.B_im[x[:, t]]
            for _ in range(self.K):
                g = self.mu - beta * (re * re + im * im)
                lre, lim = g * re - self.omega * im, g * im + self.omega * re
                cre, cim = re @ Cr.T - im @ Ci.T, re @ Ci.T + im @ Cr.T
                re, im = re + self.dt * (lre + cre + ure), im + self.dt * (lim + cim + uim)
                hr.append(re); hi.append(im)
            if intervene is not None and t == at:
                re, im = apply_intervention(intervene, re, im)
            mx = max(mx, float((re * re + im * im).max().detach().sqrt()))
        self.max_abs, self.substeps_run = mx, T * self.K
        self.last_state = (re.detach(), im.detach())
        return re, im, hr, hi

    def edges(self):
        """Each unit's top-k partners by coupling magnitude (structural; selection carries no gradient)."""
        return (self.C_re ** 2 + self.C_im ** 2).detach().topk(self.edges_k, dim=1).indices   # (N, k)

    def features(self, x, intervene=None, at=None):
        re, im, hr, hi = self.rollout(x, intervene, at)
        B = x.shape[0]
        feats = [] if self.full_readout == "edges_only" else [re, im]
        if self.full_readout == "act":
            pass
        elif self.full_readout == "cdft":
            zc = torch.fft.fft(torch.complex(torch.stack(hr[-self.W:], -1), torch.stack(hi[-self.W:], -1)), dim=-1)
            feats += [zc.real.reshape(B, -1), zc.imag.reshape(B, -1)]
        else:   # edges, edges_only
            idx = self.edges()
            rj, ij = re[:, idx], im[:, idx]                       # (B, N, k)
            ri, ii = re[:, :, None], im[:, :, None]
            feats += [(ri * rj + ii * ij).reshape(B, -1),        # Re z_i conj(z_j)
                      (ii * rj - ri * ij).reshape(B, -1)]        # Im z_i conj(z_j)
        return torch.cat(feats, -1)

    def forward(self, x, intervene=None, at=None):
        return self.out(self.features(x, intervene, at))


def build(kind, vocab, out, size, cfg):
    if kind in "ABCDEF":
        return build_smoke(kind, vocab, out, size, cfg)
    o = cfg["oscillator"]
    kw = dict(dt=o["dt"], substeps=o["substeps"], window=o["spectral_window"])
    if kind == "Cf":      # model C's dynamics and readout, with the full intervention set
        return OscFull(vocab, out, size, readout="act", **kw)
    if kind == "R":       # control: rotation removed (omega = 0, frozen), otherwise as Cf
        m = OscFull(vocab, out, size, readout="act", **kw)
        with torch.no_grad():
            m.omega.zero_()
        m.omega.requires_grad_(False)
        return m
    if kind == "G":
        return OscFull(vocab, out, size, readout="cdft", **kw)
    if kind == "H":
        return OscFull(vocab, out, size, readout="edges", edges_k=o["sparse_k"], **kw)
    raise ValueError(kind)


def matched_size(kind, vocab, out, target, cfg, lo=4, hi=400):
    from .models import n_params
    best = min(range(lo, hi), key=lambda s: abs(n_params(build(kind, vocab, out, s, cfg)) - target))
    return best, n_params(build(kind, vocab, out, best, cfg))


def diagnostics(re, im):
    """Dynamics diagnostics on a batch of final states (rev12.5 Section 17.2).
    energy: mean sum |z_i|^2 (activity, not hardware energy).
    eff_dim: participation ratio of the covariance spectrum of [re, im] across the batch.
    coherence: amplitude-weighted order parameter |sum_i z_i| / sum_i |z_i|, averaged; near 1 means
    synchronization collapse."""
    z = torch.complex(re, im)
    energy = float((z.abs() ** 2).sum(1).mean())
    X = torch.cat([re, im], 1); X = X - X.mean(0)
    X = X.double()
    try:   # singular values are robust where eigh on X^T X can fail to converge
        ev = torch.linalg.svdvals(X) ** 2 / max(1, X.shape[0] - 1)
        eff = float(ev.sum() ** 2 / (ev ** 2).sum().clamp(min=1e-12))
    except RuntimeError:
        eff = float("nan")
    coh = float((z.sum(1).abs() / z.abs().sum(1).clamp(min=1e-12)).mean())
    return {"energy": energy, "eff_dim": eff, "coherence": coh}


def rewire(m, seed=0):
    """Random rewiring of matched edges: the same coupling values, permuted to random positions
    (one permutation for real and imaginary parts). Acute; the model is not retrained."""
    import copy
    r = copy.deepcopy(m)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(r.C_re.numel(), generator=g)
    with torch.no_grad():
        r.C_re.copy_(r.C_re.flatten()[perm].view_as(r.C_re))
        r.C_im.copy_(r.C_im.flatten()[perm].view_as(r.C_im))
    return r
