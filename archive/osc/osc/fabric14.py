"""Rev14 geometric phasor fabric (uca-tests/unified-computational-architecture-rev14.md, §4-§7).

One-step transition (§4.1), per input x_t:
  1. context register rho_t = (1-a_t) rho_{t-1} + a_t e^{i phi[x_{t-1}]} (t >= 1), rho_0 = 1,
     per-unit frame f_t = rho_t/|rho_t| if |rho_t| >= rho_min else f_{t-1} (f_0 = 1); write w_t = B[x_t] * f_t
  2. coupling C (dense at Stage 1)
  3. K substeps: exact rotation z <- e^{i omega dt} z (or forward Euler for the §4.5 design),
     z <- z + dt[(mu - beta|z|^2) z + C z + w_t], projection for variant N.
Readout: activation (+) unbind features z_T * e^{-i phi[x_T]} (Hk).

bind modes: "register" (learned scalar gate), "prev" (a = 1, the rev13.1 previous-token prior),
"none" (w = B[x_t]), "bilinear" (w = W[x_{t-1}] * B[x_t], free complex W: matched-prior control, §15).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fn
from torch import nn


class Fabric14(nn.Module):
    def __init__(self, vocab, out, units, *, dt=0.1, substeps=2, integrator="exact", c_scale=0.2,
                 learn_omega=True, omega_zero=False, bind="register", unbind=True, unit_modulus=False,
                 rho_min=0.1, think=0, gate_bias=4.0, query="last", eps_q=0.1, q_bias=4.0):
        super().__init__()
        N = units
        self.vocab, self.N, self.dt, self.K = vocab, N, dt, substeps
        self.integrator, self.bind, self.unbind, self.unit = integrator, bind, unbind, unit_modulus
        self.rho_min, self.think = rho_min, think
        self.query, self.eps_q = query, eps_q
        self.mu = nn.Parameter(torch.zeros(N))
        om = torch.zeros(N) if omega_zero else torch.empty(N).uniform_(0.5, 3.0)
        self.omega = nn.Parameter(om, requires_grad=learn_omega and not omega_zero)
        self.beta_raw = nn.Parameter(torch.full((N,), 0.5413))
        self.C_re = nn.Parameter(torch.randn(N, N) * c_scale / math.sqrt(N))
        self.C_im = nn.Parameter(torch.randn(N, N) * c_scale / math.sqrt(N))
        self.B_re = nn.Parameter(torch.randn(vocab, N))
        self.B_im = nn.Parameter(torch.randn(vocab, N))
        self.phi = nn.Parameter(torch.rand(vocab, N) * 2 * math.pi)
        if bind == "register":
            self.u_a = nn.Parameter(torch.zeros(4 * N))
            self.b_a = nn.Parameter(torch.tensor(float(gate_bias)))
        if bind == "bilinear":
            a = torch.rand(vocab, N) * 2 * math.pi
            self.W_re, self.W_im = nn.Parameter(torch.cos(a)), nn.Parameter(torch.sin(a))
        if query == "register":   # query register (rev14.1): content-gated pointer to the query token
            self.u_c = nn.Parameter(torch.zeros(2 * N))
            self.b_c = nn.Parameter(torch.tensor(float(q_bias)))          # c ~ 0.98: starts as the last-token query
        n_feat = 1 + (1 if unbind else 0) + (2 if (unbind and query == "register") else 0)
        self.out = nn.Linear(2 * N * n_feat, out)
        self.stats = {}

    # -- dynamics ---------------------------------------------------------------------------------
    def substep(self, re, im, ure, uim, beta, Cr, Ci):
        dt = self.dt
        if self.integrator == "exact":
            c, s = torch.cos(self.omega * dt), torch.sin(self.omega * dt)
            re, im = re * c - im * s, re * s + im * c
            g = self.mu - beta * (re * re + im * im)
            dre, dim_ = g * re, g * im
        else:  # forward Euler on the full linear part (rev12/13 integrator)
            g = self.mu - beta * (re * re + im * im)
            dre, dim_ = g * re - self.omega * im, g * im + self.omega * re
        cre, cim = re @ Cr.T - im @ Ci.T, re @ Ci.T + im @ Cr.T
        re, im = re + dt * (dre + cre + ure), im + dt * (dim_ + cim + uim)
        if self.unit:
            mod = torch.sqrt(re * re + im * im)
            keep = mod < 1e-4
            mod = mod.clamp(min=1e-8)
            re = torch.where(keep, re, re / mod); im = torch.where(keep, im, im / mod)
        return re, im

    def init_state(self, Bsz):
        re = torch.ones(Bsz, self.N) if self.unit else torch.zeros(Bsz, self.N)
        return re, torch.zeros(Bsz, self.N)

    def rollout(self, x, intervene=None, at=None, return_traj=False):
        Bsz, T = x.shape
        re, im = self.init_state(Bsz)
        beta, Cr, Ci = Fn.softplus(self.beta_raw), self.C_re, self.C_im
        rre, rim = torch.ones(Bsz, self.N), torch.zeros(Bsz, self.N)      # rho_0 = 1
        fre, fim = rre, rim                                                # f_0 = 1
        fallbacks, steps_seen, mx = 0.0, 0, 0.0
        qre, qim = torch.zeros(Bsz, self.N), torch.zeros(Bsz, self.N)
        for t in range(T):
            bre, bim = self.B_re[x[:, t]], self.B_im[x[:, t]]
            if t > 0 and self.bind in ("register", "prev"):
                pa = self.phi[x[:, t - 1]]
                ere, eim = torch.cos(pa), torch.sin(pa)
                if self.bind == "prev":
                    fre, fim = ere, eim
                else:
                    feat = torch.cat([self.B_re[x[:, t - 1]], self.B_im[x[:, t - 1]], bre, bim], -1)
                    a = torch.sigmoid(feat @ self.u_a + self.b_a).unsqueeze(-1)
                    rre, rim = (1 - a) * rre + a * ere, (1 - a) * rim + a * eim
                    mod = torch.sqrt(rre * rre + rim * rim)
                    ok = mod >= self.rho_min
                    safe = mod.clamp(min=1e-8)
                    fre, fim = torch.where(ok, rre / safe, fre), torch.where(ok, rim / safe, fim)
                    fallbacks += float((~ok).float().mean()); steps_seen += 1
                ure, uim = bre * fre - bim * fim, bre * fim + bim * fre
            elif t > 0 and self.bind == "bilinear":
                wre, wim = self.W_re[x[:, t - 1]], self.W_im[x[:, t - 1]]
                ure, uim = bre * wre - bim * wim, bre * wim + bim * wre
            else:
                ure, uim = bre, bim
            if self.query == "register":
                c = torch.sigmoid(torch.cat([bre, bim], -1) @ self.u_c + self.b_c).unsqueeze(-1)
                pq = self.phi[x[:, t]]
                qre, qim = (1 - c) * qre + c * torch.cos(pq), (1 - c) * qim + c * torch.sin(pq)
            for _ in range(self.K):
                re, im = self.substep(re, im, ure, uim, beta, Cr, Ci)
            if intervene is not None and t == at:
                re, im = intervention(intervene, re, im)
            mx = max(mx, float(torch.sqrt(re * re + im * im).max().detach()))
        zero = torch.zeros_like(re)
        for _ in range(self.think):
            for _ in range(self.K):
                re, im = self.substep(re, im, zero, zero, beta, Cr, Ci)
        self.stats = {"max_abs": mx, "fallback_rate": fallbacks / max(1, steps_seen)}
        self.q_frame = (qre, qim)
        return re, im

    def features(self, x, re, im):
        feats = [re, im]
        if self.unbind:
            a = -self.phi[x[:, -1]]
            c, s = torch.cos(a), torch.sin(a)
            feats += [re * c - im * s, re * s + im * c]
            if self.query == "register":
                qre, qim = self.q_frame
                nq = torch.sqrt(qre * qre + qim * qim + self.eps_q ** 2)
                fr, fi = qre / nq, -qim / nq                       # conj of the smooth-normalized frame
                hre, him = re * fr - im * fi, re * fi + im * fr    # z * conj(q)
                feats += [hre, him, hre * c - him * s, hre * s + him * c]   # Hq-register, and x (last-token unbind)
        return torch.cat(feats, -1)

    def forward(self, x, intervene=None, at=None, readout_rotate=None):
        re, im = self.rollout(x, intervene, at)
        if readout_rotate is not None:       # rotation-law unit tests (§14.3)
            c, s = math.cos(readout_rotate), math.sin(readout_rotate)
            re, im = re * c - im * s, re * s + im * c
        return self.out(self.features(x, re, im))

    # -- §4.4 monitoring --------------------------------------------------------------------------
    def jacobian_radius(self, x_tok, z=None):
        """Spectral radius of the real-coordinate Jacobian of one input step (all K substeps) for
        input token x_tok, at state z (real 2N vector; default 0). Write is held fixed."""
        N = self.N
        beta = Fn.softplus(self.beta_raw).detach()
        Cr, Ci = self.C_re.detach(), self.C_im.detach()
        ure, uim = self.B_re[x_tok].detach()[None], self.B_im[x_tok].detach()[None]
        z0 = torch.zeros(2 * N) if z is None else z.detach()

        def f(v):
            re, im = v[:N][None], v[N:][None]
            for _ in range(self.K):
                re, im = self.substep(re, im, ure, uim, beta, Cr, Ci)
            return torch.cat([re[0], im[0]])
        with torch.no_grad():
            pass
        J = torch.autograd.functional.jacobian(f, z0)
        return float(torch.linalg.eigvals(J).abs().max())


def intervention(kind, re, im):
    """§18 acute interventions on the state."""
    if kind == "phase":       # per-unit random phase
        a = torch.rand_like(re) * 2 * math.pi
        c, s = torch.cos(a), torch.sin(a)
        return re * c - im * s, re * s + im * c
    if kind == "amplitude":   # per-unit amplitude scale U[0.5, 1.5]
        k = 0.5 + torch.rand_like(re)
        return re * k, im * k
    if kind == "global":      # one common rotation
        a = torch.rand(re.shape[0], 1) * 2 * math.pi
        c, s = torch.cos(a), torch.sin(a)
        return re * c - im * s, re * s + im * c
    if kind == "reset":
        return torch.zeros_like(re), torch.zeros_like(im)
    raise ValueError(kind)
