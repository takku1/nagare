"""Rev15 geometric phasor fabric (uca-tests/unified-computational-architecture-rev15.md, §5).

Extends the frozen rev14 primitive (osc/fabric14.py) with:
  * query register q_t with gate modes  G0 "token" | G1 "state" | G2 "rel"   (§5.4)
  * coupling ablation  couple="dense" | "none"                                 (§9, A-COUP)
  * frozen fabric      freeze_fabric=True (C, omega, mu, beta not learned)     (§9, A-FROZ)
  * dynamics           "fabric" | "sum" (no dynamics: FHRR accumulator)       (§9, C-FHRR)
  * instrumentation    record=True stores gate values, query states, |q|      (§13)

One input step t (§5.1):
  write   w_t = B[x_t] * f_t                      (bind="register"/"prev"), W[x_{t-1}] * B[x_t] ("bilinear"), B[x_t] ("none")
  query   q_t = (1 - c_t) q_{t-1} + c_t e^{i phi[x_t]}
  fabric  K substeps: z <- e^{i omega dt} z ;  z <- z + dt[(mu - beta|z|^2) z + C z + w_t]
          or, for dynamics="sum":  z <- z + w_t
Readout features: [z, z*conj(e^{i phi[x_T]}), z*conj(q~_T), z*conj(q~_T)*conj(e^{i phi[x_T]})], q~ = q / sqrt(|q|^2 + eps_q^2).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fn
from torch import nn


def cmul(ar, ai, br, bi):
    return ar * br - ai * bi, ar * bi + ai * br


_SKEW = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def so4_act(qre, qim, ps):
    """Rotate each block (re_2k, im_2k, re_2k+1, im_2k+1) of q by R = expm(skew(ps)), ps (B, N/2, 6)."""
    Bsz, H = ps.shape[0], ps.shape[1]
    S = torch.zeros(Bsz, H, 4, 4, dtype=ps.dtype)
    for k, (a, b) in enumerate(_SKEW):
        S[..., a, b], S[..., b, a] = ps[..., k], -ps[..., k]
    R = torch.linalg.matrix_exp(S)
    e, o = slice(0, 2 * H, 2), slice(1, 2 * H, 2)      # an odd last unit is left unrotated
    v = torch.stack([qre[:, e], qim[:, e], qre[:, o], qim[:, o]], -1)   # (B, H, 4)
    v = (R @ v.unsqueeze(-1)).squeeze(-1)
    re, im = qre.clone(), qim.clone()
    re[:, e], im[:, e], re[:, o], im[:, o] = v[..., 0], v[..., 1], v[..., 2], v[..., 3]
    return re, im


def qexp(v):
    """Unit quaternion exp((0, v)) = (cos|v|, sin|v| v/|v|), v (..., 3); smooth at 0."""
    th = torch.sqrt((v * v).sum(-1, keepdim=True) + 1e-12)
    return torch.cat([torch.cos(th), torch.sin(th) / th * v], -1)


def qmul(p, q):
    """Hamilton product of quaternions (..., 4)."""
    a1, b1, c1, d1 = p.unbind(-1)
    a2, b2, c2, d2 = q.unbind(-1)
    return torch.stack([a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2, a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
                        a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2, a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2], -1)


def so4_act_q(qre, qim, ps):
    """rev16 closed form of the SO(4) block action: v <- exp(a) v exp(b), ps = (a, b) (B, N/2, 6).
    Every SO(4) rotation has this form (isoclinic decomposition); no matrix exponential is needed."""
    H = ps.shape[1]
    e, o = slice(0, 2 * H, 2), slice(1, 2 * H, 2)
    v = torch.stack([qre[:, e], qim[:, e], qre[:, o], qim[:, o]], -1)
    v = qmul(qmul(qexp(ps[..., :3]), v), qexp(ps[..., 3:]))
    re, im = qre.clone(), qim.clone()
    re[:, e], im[:, e], re[:, o], im[:, o] = v[..., 0], v[..., 1], v[..., 2], v[..., 3]
    return re, im


class Fabric15(nn.Module):
    def __init__(self, vocab, out, units, *, dt=0.1, substeps=2, c_scale=0.2, learn_omega=True,
                 omega_zero=False, bind="register", gate_bias=4.0, rho_min=0.1, unbind=True,
                 query="register", gate="token", q_bias=-1.0, eps_q=0.1, couple="dense",
                 freeze_fabric=False, dynamics="fabric", act=False):
        super().__init__()
        N = units
        self.vocab, self.N, self.dt, self.K = vocab, N, dt, substeps
        self.bind, self.unbind, self.rho_min = bind, unbind, rho_min
        self.query, self.gate, self.eps_q = query, gate, eps_q
        self.couple, self.dynamics, self.act = couple, dynamics, act
        self.mu = nn.Parameter(torch.zeros(N))
        om = torch.zeros(N) if omega_zero else torch.empty(N).uniform_(0.5, 3.0)
        self.omega = nn.Parameter(om, requires_grad=learn_omega and not omega_zero)
        self.beta_raw = nn.Parameter(torch.full((N,), 0.5413))
        cs = 0.0 if couple == "none" else c_scale
        self.C_re = nn.Parameter(torch.randn(N, N) * cs / math.sqrt(N), requires_grad=couple != "none")
        self.C_im = nn.Parameter(torch.randn(N, N) * cs / math.sqrt(N), requires_grad=couple != "none")
        self.B_re = nn.Parameter(torch.randn(vocab, N))
        self.B_im = nn.Parameter(torch.randn(vocab, N))
        self.phi = nn.Parameter(torch.rand(vocab, N) * 2 * math.pi)
        if bind == "register":
            self.u_a = nn.Parameter(torch.zeros(4 * N))
            self.b_a = nn.Parameter(torch.tensor(float(gate_bias)))
        if bind == "bilinear":
            a = torch.rand(vocab, N) * 2 * math.pi
            self.W_re, self.W_im = nn.Parameter(torch.cos(a)), nn.Parameter(torch.sin(a))
        if query == "register":
            gin = {"token": 2, "state": 6, "rel": 4}[gate] * N
            self.u_c = nn.Parameter(torch.zeros(gin))        # zero: every gate mode starts as c = sigmoid(q_bias)
            self.b_c = nn.Parameter(torch.tensor(float(q_bias)))
            if act in ("so4", "so4q"):   # non-commuting action: SO(4) block per pair of units, R = expm(skew(psi[x]))
                self.psi = nn.Parameter(torch.zeros(vocab, N // 2, 6))
            elif act:   # T-LIMIT (i): every token may rotate the held query, q <- q * e^{i psi[x]} (psi = 0 at init)
                self.psi = nn.Parameter(torch.zeros(vocab, N))
        if freeze_fabric:
            for p in (self.mu, self.omega, self.beta_raw, self.C_re, self.C_im):
                p.requires_grad_(False)
        n_feat = 1 + (1 if unbind else 0) + (2 if (unbind and query == "register") else 0)
        self.out = nn.Linear(2 * N * n_feat, out)
        self.record = False
        self.stats, self.trace = {}, {}

    # -- dynamics ---------------------------------------------------------------------------------
    def substep(self, re, im, ure, uim, beta, Cr, Ci):
        dt = self.dt
        c, s = torch.cos(self.omega * dt), torch.sin(self.omega * dt)
        re, im = re * c - im * s, re * s + im * c
        g = self.mu - beta * (re * re + im * im)
        dre, dim_ = g * re, g * im
        if self.couple == "none":
            cre = cim = 0.0
        else:
            cre, cim = re @ Cr.T - im @ Ci.T, re @ Ci.T + im @ Cr.T
        return re + dt * (dre + cre + ure), im + dt * (dim_ + cim + uim)

    def gate_value(self, bre, bim, qre, qim, re, im):
        if self.gate == "token":
            feat = torch.cat([bre, bim], -1)
        elif self.gate == "state":
            feat = torch.cat([bre, bim, qre, qim, re, im], -1)
        else:  # rel: incoming content relative to the held query, plus fabric state
            rre, rim = cmul(bre, bim, qre, -qim)
            feat = torch.cat([rre, rim, re, im], -1)
        return torch.sigmoid(feat @ self.u_c + self.b_c)

    def rollout(self, x, intervene=None, at=None):
        Bsz, T = x.shape
        N = self.N
        re, im = torch.zeros(Bsz, N), torch.zeros(Bsz, N)
        beta, Cr, Ci = Fn.softplus(self.beta_raw), self.C_re, self.C_im
        rre, rim = torch.ones(Bsz, N), torch.zeros(Bsz, N)
        fre, fim = rre, rim
        qre, qim = torch.zeros(Bsz, N), torch.zeros(Bsz, N)
        fallbacks, steps_seen, mx = 0.0, 0, 0.0
        rec = self.record
        cs, qs, ws = [], [], []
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
                ure, uim = cmul(bre, bim, fre, fim)
            elif t > 0 and self.bind == "bilinear":
                ure, uim = cmul(bre, bim, self.W_re[x[:, t - 1]], self.W_im[x[:, t - 1]])
            else:
                ure, uim = bre, bim
            if self.query == "register":
                c = self.gate_value(bre, bim, qre, qim, re, im).unsqueeze(-1)
                pq = self.phi[x[:, t]]
                if self.act == "so4":
                    qre, qim = so4_act(qre, qim, self.psi[x[:, t]])
                elif self.act == "so4q":
                    qre, qim = so4_act_q(qre, qim, self.psi[x[:, t]])
                elif self.act:
                    ps = self.psi[x[:, t]]
                    qre, qim = cmul(qre, qim, torch.cos(ps), torch.sin(ps))
                qre, qim = (1 - c) * qre + c * torch.cos(pq), (1 - c) * qim + c * torch.sin(pq)
                if rec:
                    cs.append(c.squeeze(-1).detach()); qs.append((qre.detach(), qim.detach()))
            if rec:
                ws.append((ure.detach(), uim.detach()))
            if self.dynamics == "sum":
                re, im = re + ure, im + uim
            else:
                for _ in range(self.K):
                    re, im = self.substep(re, im, ure, uim, beta, Cr, Ci)
            if intervene is not None and t == at:
                re, im = intervention(intervene, re, im)
            mx = max(mx, float(torch.sqrt(re * re + im * im).max().detach()))
        self.stats = {"max_abs": mx, "fallback_rate": fallbacks / max(1, steps_seen)}
        self.q_frame = (qre, qim)
        if rec:
            self.trace = {"c": torch.stack(cs, 1) if cs else None, "q": qs, "w": ws}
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
                hre, him = cmul(re, im, qre / nq, -qim / nq)
                feats += [hre, him, hre * c - him * s, hre * s + him * c]
        return torch.cat(feats, -1)

    def forward(self, x, intervene=None, at=None, readout_rotate=None):
        re, im = self.rollout(x, intervene, at)
        if readout_rotate is not None:
            c, s = math.cos(readout_rotate), math.sin(readout_rotate)
            re, im = re * c - im * s, re * s + im * c
        return self.out(self.features(x, re, im))


def intervention(kind, re, im):
    if kind == "phase":
        a = torch.rand_like(re) * 2 * math.pi
        return cmul(re, im, torch.cos(a), torch.sin(a))
    if kind == "amplitude":
        k = 0.5 + torch.rand_like(re)
        return re * k, im * k
    if kind == "global":
        a = torch.rand(re.shape[0], 1) * 2 * math.pi
        return cmul(re, im, torch.cos(a), torch.sin(a))
    if kind == "reset":
        return torch.zeros_like(re), torch.zeros_like(im)
    raise ValueError(kind)


class RealBil15(nn.Module):
    """C-RBIL control (§9): the same operations with real vectors in place of phasors. State h in R^{2N}
    (same number of reals as N complex units); write W[x_{t-1}] * B[x_t]; unbind h * U[x_T];
    query register q_t = (1-c) q + c U[x_t]; dynamics h <- h + dt[(mu - beta h^2) h + A h + w]."""

    def __init__(self, vocab, out, units, *, dt=0.1, substeps=2, c_scale=0.2, q_bias=-1.0, act=False):
        super().__init__()
        D = 2 * units
        self.D, self.dt, self.K = D, dt, substeps
        self.mu = nn.Parameter(torch.zeros(D))
        self.beta_raw = nn.Parameter(torch.full((D,), 0.5413))
        self.A = nn.Parameter(torch.randn(D, D) * c_scale / math.sqrt(D))
        self.B = nn.Parameter(torch.randn(vocab, D))
        self.W = nn.Parameter(torch.randn(vocab, D).sign())
        self.U = nn.Parameter(torch.randn(vocab, D).sign())
        self.u_c = nn.Parameter(torch.zeros(D))
        self.b_c = nn.Parameter(torch.tensor(float(q_bias)))
        self.act = act
        if act == "rot":   # exact rotation of coordinate pairs (q_i, q_{i+D/2}) by psi[x] (control for T-LIMIT i)
            self.psi = nn.Parameter(torch.zeros(vocab, D // 2))
        elif act:          # real diagonal action on the query, q <- q * (1 + psi[x])
            self.psi = nn.Parameter(torch.zeros(vocab, D))
        self.out = nn.Linear(4 * D, out)
        self.stats = {}

    def forward(self, x, **_):
        Bsz, T = x.shape
        h, q = torch.zeros(Bsz, self.D), torch.zeros(Bsz, self.D)
        beta = Fn.softplus(self.beta_raw)
        for t in range(T):
            b = self.B[x[:, t]]
            w = b * self.W[x[:, t - 1]] if t > 0 else b
            c = torch.sigmoid(b @ self.u_c + self.b_c).unsqueeze(-1)
            if self.act == "rot":
                ps, H = self.psi[x[:, t]], self.D // 2
                c_, s_ = torch.cos(ps), torch.sin(ps)
                q = torch.cat([c_ * q[:, :H] - s_ * q[:, H:], s_ * q[:, :H] + c_ * q[:, H:]], 1)
            elif self.act:
                q = q * (1 + self.psi[x[:, t]])
            q = (1 - c) * q + c * self.U[x[:, t]]
            for _ in range(self.K):
                h = h + self.dt * ((self.mu - beta * h * h) * h + h @ self.A.T + w)
        u = self.U[x[:, -1]]
        qn = q / torch.sqrt(q * q + 0.01)
        return self.out(torch.cat([h, h * u, h * qn, h * qn * u], -1))
