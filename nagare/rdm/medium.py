"""RDM-01: the first implementation of the Reflexive Dynamical Medium (docs/current/Nagare-RDM-Theory.md).

One medium, three kinds of state:
    z  (B, N)     fast activity of N scalar units
    S  (B, N, N)  fast synaptic state, nonzero only on the edges of a sparse local graph A
    m  (B, N)     local modulators (write gate), with abar (B, N) the unit's activity average

One input step t (theory §4.2, execution order):
    1. drive d_t = E[x_t]; prediction of that drive from the current state through the same synapses,
       dhat_t = ((W + S_t) * A) z_t; error eps_t = d_t - dhat_t                       (prediction error, §4.2)
    2. z_{t+1} = phi(a * z_t + gain(m_{t-1}) * ((W + S_t) * A) z_t + d_t + b)          (local, no global op)
    3. abar <- (1 - kappa) abar + kappa z_{t+1}^2;  m_t = mu(local eps^2, abar - a_star)
    4. S_{t+1} = lam * S_t + eta(m_t) / (1 + |z_N(i)|^2) * (eps_t z_t^T) * A            (normalized; retention separate)

Arms (theory §8.1) are configurations of this one class:
    A0  write="none"                  activity only
    A1  write="hebb"                  S += eta z_{t+1} z_t^T
    A2  write="delta"                 S += eta eps z_t^T, constant eta
    A3  write="delta", gate="smooth" | "step"   eta = eta0 + eta1 g(m)
    dense=True                        A = all ones (cost of locality)
    linear=True                       phi = identity
    leak=True                         z <- (1-alpha) z + alpha phi(.), per-unit alpha (timescale hierarchy)
    error="perturb"                   the rev17 error eps = z_{t+1} - Phi(z_t, 0) (declared variant; see theory §4.2)
    freeze_S=True / const_m=True      ablations of §8.3

Inside an episode only these laws run; across episodes autograd trains the law's parameters through the
unrolled episode. S and m are state, never parameters.
"""
from __future__ import annotations

import math

import os
import torch

# Tiny models: extra threads only contend for the CPU. Override with NAGARE_THREADS.
torch.set_num_threads(int(os.environ.get("NAGARE_THREADS", "4")))
from torch import nn


def ring_graph(N: int, degree: int) -> torch.Tensor:
    """Sparse local graph: unit i connects to its `degree` nearest neighbours on a ring (no self-edge)."""
    A = torch.zeros(N, N)
    for k in range(1, degree // 2 + 1):
        idx = torch.arange(N)
        A[idx, (idx + k) % N] = 1
        A[idx, (idx - k) % N] = 1
    return A


def block_graph(N: int, groups: int = 4, local: int = 6, cross: int = 2, seed: int = 314159) -> torch.Tensor:
    """RDM-02 / DFO-DP topology: `groups` populations of N/groups units, each unit with `local` ring neighbours
    inside its population and `cross` sources in other populations (fixed seed). Same degree as ring_graph(N, 8)."""
    n = N // groups
    A = torch.zeros(N, N)
    g = torch.Generator().manual_seed(seed)
    for p in range(groups):
        base = p * n
        for i in range(n):
            for k in range(1, local // 2 + 1):
                A[base + i, base + (i + k) % n] = 1
                A[base + i, base + (i - k) % n] = 1
            others = torch.tensor([j for j in range(N) if j // n != p])
            A[base + i, others[torch.randperm(len(others), generator=g)[:cross]]] = 1
    return A


class _StepSTE(torch.autograd.Function):
    """Hard step forward, sigmoid gradient backward (for the step-shaped write gate)."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        s = torch.sigmoid(x)
        return g * s * (1 - s)


class Medium(nn.Module):
    def __init__(self, vocab: int, out: int, units: int = 64, *, degree: int = 8, write: str = "delta",
                 gate: str = "none", error: str = "predict", dense: bool = False, linear: bool = False,
                 freeze_S: bool = False, const_m: bool = False, think: int = 1, leak: bool | float = False, latch: bool = False, w_scale: float = 0.5,
                 lam_init: float = 0.999, eta_init: float = 0.5,
                 mod_drive: bool = False, tag: str = "none", tag_gate: str = "oracle", tag_k: int = 4,
                 gate_floor: bool = False, now: str = "none", now_read: bool = False, now_gated: bool = False,
                 topology: str = "ring", comm: str = "none"):
        super().__init__()
        assert write in ("none", "hebb", "delta") and gate in ("none", "smooth", "step")
        assert error in ("predict", "perturb")
        N = units
        self.N, self.write, self.gate, self.error = N, write, gate, error
        self.linear, self.freeze_S, self.const_m, self.think, self.leak = linear, freeze_S, const_m, think, leak
        self.latch = latch
        # Sprint 3 arms (theory §4.3-§4.4, §8.1):
        #   mod_drive  A3d: the modulator also reads its own drive d_i and activity z_i (learned relevance, no labels)
        #   tag        A2T: retrieval-tag write dS = eta_T * g * (H o A) / norm, with H =
        #                "hebb"    z_t z_t^T          (symmetric, theory §8.1 form)
        #                "hebbdir" z_{t+1} z_t^T      (temporally directed: post at t+1, pre at t)
        #                "anti"    -z_t z_t^T
        #                "rand"    random matrix with the same per-sample Frobenius norm as z_t z_t^T (energy control)
        #   tag_gate   "oracle": g = 1 for tag_k steps from retrieval (two steps after QUERY);
        #              "shift":  same window length at a random, query-independent position (timing control);
        #              "learned": g = sigmoid(v.d + u.z + c), per unit
        #   gate_floor A3s-floor: within the same oracle window the gated rate is floored at the ungated rate
        assert tag in ("none", "hebb", "hebbdir", "anti", "rand") and tag_gate in ("oracle", "shift", "learned")
        self.mod_drive, self.tag, self.tag_gate, self.tag_k, self.gate_floor = mod_drive, tag, tag_gate, tag_k, gate_floor
        #   now        A2N (theory §4.4, hold by re-storing): in the relevance window the same delta rule writes one more
        #              association, from a learned "now" pattern c to the retrieved state: dS = eta_N g (z_{t+1} - C c) c^T / (1+|c|^2).
        #              Reading with c (any input whose drive resembles c, e.g. the operator token) retrieves the one held item
        #              with no key; a later write under c overwrites it (release by the delta rule's own error term).
        #              "oracle": g from the oracle window; "learned": g = sigmoid(v.d + u.z + c0), per unit.
        assert now in ("none", "oracle", "learned")
        self.now = now
        self.now_read = now_read      # read the now-key back every step: drive += beta * (W+S)c
        #   now_gated  A2G (review 4, gated sample-and-hold): ONE content-free gate g_t opens the write and closes the read,
        #              drive += beta (1 - g) (W+S)c ;  dS_i = g rho (z_{t+1} - C c)_i (A_i o c) / |A_i o c|^2
        #              Per-row normalization makes rho the exact fraction of the slot replaced per step (rho -> 1: overwrite);
        #              closing the read while writing opens the loop that kept the old item (archive/2026-12-11-nagare-pre-core/experiments/nowcausal.py).
        #              With now="learned" the gate is one scalar per sample: g = sigmoid(<v, d> + <u, z> + c0).
        self.now_gated = now_gated
        self.now_fade = None          # set by an oracle-fading trainer; None at evaluation (no oracle)
        assert not now_gated or (now != "none" and now_read)
        assert topology in ("ring", "blocks") and comm in ("none", "static", "edge", "edge_rec")
        A0 = (torch.ones(N, N) - torch.eye(N) if dense else
              block_graph(N) if topology == "blocks" else ring_graph(N, degree))
        self.register_buffer("A", A0)
        # DFO compatibility track (docs/archive/2026-12-11-dfo-v0.5/nagare-dfo-v0.5.html, D0-A/D1-A/D2-A): communication G multiplies the
        # recurrent transmission only; the prediction error stays ungated and A2's update order is untouched.
        #   comm "static"   learned constant per-edge gain sigma(theta_ij) (the matched static control)
        #        "edge"     D1: G = sigma(f(xi)), f a shared 7-8-1 MLP on xi_ij = [z_i, z_j, m_i, m_j, M_ij, z_i z_j, r_ij=0]
        #        "edge_rec" D2: G = sigma(r_t), r_{t+1} = (1 - beta) r_t + beta f(xi_t), beta = 0.5, r_0 = 0
        self.comm, self.topology = comm, topology
        ii, jj = A0.nonzero(as_tuple=True)
        self.register_buffer("e_i", ii); self.register_buffer("e_j", jj)
        if comm == "static":
            self.g_theta = nn.Parameter(torch.full((len(ii),), 4.0))          # sigma(4) ~ 0.98: starts near A2
        if comm in ("edge", "edge_rec"):
            self.gf1 = nn.Linear(7, 8)
            nn.init.xavier_uniform_(self.gf1.weight); nn.init.zeros_(self.gf1.bias)
            self.gf2 = nn.Linear(8, 1)
            nn.init.normal_(self.gf2.weight, std=0.01); nn.init.constant_(self.gf2.bias, 4.0 / 4)    # gain starts ~0.95
        self._r = None
        deg = float(self.A.sum(1).mean())
        self.E = nn.Parameter(torch.randn(vocab, N) / math.sqrt(N) * 2.0)
        self.W = nn.Parameter(torch.randn(N, N) * w_scale / math.sqrt(deg))
        self.a = nn.Parameter(torch.full((N,), 0.5))
        self.b = nn.Parameter(torch.zeros(N))
        self.lam_raw = nn.Parameter(torch.full((N,), math.log(lam_init / (1 - lam_init))))
        self.eta_raw = nn.Parameter(torch.tensor(math.log(math.expm1(eta_init))))      # softplus^-1; stable for eta < 2
        if gate != "none":
            # mu: m = w_e * local eps^2 + w_h * (abar - a_star) + b_m ; eta = eta0 + eta1 * g(m)
            self.w_e = nn.Parameter(torch.tensor(1.0))
            self.w_h = nn.Parameter(torch.tensor(0.0))
            self.b_m = nn.Parameter(torch.tensor(0.0))
            self.eta0_raw = nn.Parameter(torch.tensor(-3.0))     # baseline write rate, softplus(-3) ~ 0.05
            self.w_g = nn.Parameter(torch.tensor(0.0))           # homeostatic gain
            self.a_star = nn.Parameter(torch.tensor(0.1))
            self.kappa_raw = nn.Parameter(torch.tensor(-2.0))    # sigmoid(-2) ~ 0.12
        if leak:
            # per-unit integration rate alpha in (0, 1): a spread of intrinsic timescales, 1 to ~30 steps (theory §2)
            n_slow = int(round(leak * N)) if isinstance(leak, float) else N
            alpha0 = torch.full((N,), 0.98)
            alpha0[:n_slow] = torch.logspace(-0.5, -1.5, n_slow) if n_slow < N else torch.logspace(0, -1.5, N).clamp(max=0.98)
            alpha0 = alpha0[torch.randperm(N, generator=torch.Generator().manual_seed(0))]
            self.alpha_raw = nn.Parameter(torch.log(alpha0 / (1 - alpha0 + 1e-4) + 1e-6))
        if latch:
            # per-unit integration rate set each step from local signals (encoding vs holding mode):
            # alpha_i = sigmoid(c_i + w_p * pred_i^2 + w_e * eps_i^2 + w_d * d_i^2)
            self.lat_c = nn.Parameter(torch.full((N,), 2.0))
            self.lat_w = nn.Parameter(torch.zeros(3))
        if mod_drive:
            assert gate != "none", "mod_drive needs a modulator (gate != none)"
            self.md_v = nn.Parameter(torch.zeros(N))      # weight on own drive d_i
            self.md_u = nn.Parameter(torch.zeros(N))      # weight on own activity z_i
        if now != "none":
            self.now_c = nn.Parameter(torch.randn(N) / math.sqrt(N) * 2.0)
            self.now_eta_raw = nn.Parameter(torch.tensor(0.5))
            self.now_beta_raw = nn.Parameter(torch.tensor(0.0))      # softplus(0) ~ 0.69
            if now_gated:
                self.now_rate_raw = nn.Parameter(torch.tensor(3.0))     # sigmoid(3) ~ 0.95 of the slot replaced per step
            if now == "learned":
                self.ng_v = nn.Parameter(torch.zeros(N)); self.ng_u = nn.Parameter(torch.zeros(N))
                self.ng_c = nn.Parameter(torch.tensor(-2.0))
        if tag != "none":
            self.tag_eta_raw = nn.Parameter(torch.tensor(-1.0))       # softplus(-1) ~ 0.31
            if tag_gate == "learned":
                self.tg_v = nn.Parameter(torch.zeros(N))
                self.tg_u = nn.Parameter(torch.zeros(N))
                self.tg_c = nn.Parameter(torch.tensor(-2.0))
        self.out = nn.Linear(N, out)
        self.trace = None
        self.record = False

    # -- pieces ---------------------------------------------------------------------------------
    def phi(self, v):
        return v if self.linear else torch.tanh(v)

    def eff(self, S):
        """Effective local connectivity (W + S) restricted to the graph, broadcast over the batch."""
        return (self.W + S) * self.A

    def comm_gain(self, z, m, S, gate_fix=None):
        """DFO communication G as a dense (B, N, N) multiplier on transmission, or None (G = 1).
        gate_fix (eval-only causal clamps): "one" -> G = 1; "freeze" -> r not updated this step."""
        if self.comm == "none" or gate_fix == "one":
            return None
        B, E = z.shape[0], len(self.e_i)
        if self.comm == "static":
            g = torch.sigmoid(self.g_theta).expand(B, E)
        else:
            i, j = self.e_i, self.e_j
            M = (self.W + S)[:, i, j]
            if self._r is None or self._r.shape[0] != B:
                self._r = torch.zeros(B, E)
            r = self._r if self.comm == "edge_rec" else torch.zeros(B, E)
            xi = torch.stack([z[:, i], z[:, j], m[:, i], m[:, j], M, z[:, i] * z[:, j], r], -1)
            f = 4 * torch.tanh(self.gf2(torch.tanh(self.gf1(xi))).squeeze(-1))
            if self.comm == "edge":
                g = torch.sigmoid(f)
            else:                                   # D2: transmit with sigma(r_t); r_{t+1} for the next step
                g = torch.sigmoid(r)
                if gate_fix != "freeze":
                    self._r = 0.5 * r + 0.5 * f
        G = torch.zeros(B, self.N, self.N)
        G[:, self.e_i, self.e_j] = g
        return G

    def fast(self, z, d, S, gain, al=None, G=None):
        """One application of Phi: unit-wise, neighbourhood sums only. G (DFO) gates transmission only."""
        E = self.eff(S) if G is None else self.eff(S) * G
        rec = torch.einsum("bij,bj->bi", E, z)
        v = self.phi(self.a * z + gain * rec + d + self.b)
        if al is None and self.leak:                       # leaky integration: slow units hold, fast units track
            al = torch.sigmoid(self.alpha_raw)
        if al is not None:
            return (1 - al) * z + al * v
        return v

    def latch_rate(self, z, d, S):
        pred = torch.einsum("bij,bj->bi", self.eff(S), z)
        e = d - pred
        w = self.lat_w
        return torch.sigmoid(self.lat_c + w[0] * pred * pred + w[1] * e * e + w[2] * d * d)

    def eta(self, m):
        e1 = nn.functional.softplus(self.eta_raw)
        if self.gate == "none":
            return e1.expand_as(m)
        e0 = nn.functional.softplus(self.eta0_raw)
        g = torch.sigmoid(m) if self.gate == "smooth" else _StepSTE.apply(m)
        return e0 + e1 * g

    # -- rollout --------------------------------------------------------------------------------
    def init_state(self, B):
        N = self.N
        z = torch.zeros(B, N)
        S = torch.zeros(B, N, N)
        abar = torch.full((B, N), float(self.a_star.detach()) if self.gate != "none" else 0.0)
        m = torch.zeros(B, N)
        return z, S, m, abar

    @staticmethod
    def oracle_window(x, k, query_token=17, shift=False):
        """(B, T) mask: 1 for k steps starting at retrieval, i.e. two steps after each QUERY token.
        An oracle: it uses the task's token semantics. Rows without QUERY get no window."""
        B, T = x.shape
        isq = (x == query_token)
        t = torch.arange(T)[None, :]
        if shift:     # query-independent timing control: same length, uniformly random start
            start = torch.randint(0, max(1, T - k), (B, 1))
            return ((t >= start) & (t < start + k)).float()
        win = torch.zeros(B, T)
        for p_ in range(T):          # a window after EVERY query (reselection tasks have two)
            m_ = isq[:, p_:p_ + 1].float()
            win = torch.maximum(win, m_ * ((t >= p_ + 2) & (t < p_ + 2 + k)).float())
        return win

    def step(self, state, d, write: bool = True, decay: bool = True, rel=None,
             now_read: bool = True, now_write: bool = True, now_target: str = "z1", beta_scale: float = 1.0,
             gate_fix: str | None = None):
        """One step. write/decay=False are intervention switches (oracle diagnostics, never used in training).
        rel: (B,) oracle relevance window value for this step (tag / gate_floor arms), or None.
        Now-key causal switches (eval only): now_read=False drops the read from the drive; now_write=False skips
        the now write; now_target="noread" writes toward the step computed without the read (removes the read's
        own contribution from the write target); beta_scale multiplies the read strength."""
        z, S, m, abar = state
        lam = torch.sigmoid(self.lam_raw)
        gain = 1.0
        if self.gate != "none":
            gain = torch.exp(self.w_g * (abar - self.a_star))
        # 2. fast step with previous modulators
        al = self.latch_rate(z, d, S) if self.latch else None
        d_in = d
        gn = None
        if self.now != "none":         # the now gate, from the state before this step
            if self.now == "oracle":
                gn = (rel if rel is not None else torch.zeros(z.shape[0]))[:, None].expand_as(z)
            elif self.now_gated:       # one content-free scalar per sample
                gn = torch.sigmoid(d @ self.ng_v + z @ self.ng_u + self.ng_c)[:, None].expand_as(z)
            else:
                gn = torch.sigmoid(self.ng_v * d + self.ng_u * z + self.ng_c)
            if self.now == "learned" and self.now_fade is not None and rel is not None:
                # oracle fading (training only): g = (1 - f) * oracle + f * learned, f ramped 0 -> 1 by the trainer
                gn = (1 - self.now_fade) * rel[:, None].expand_as(z) + self.now_fade * gn
        if self.now != "none" and self.now_read and now_read:     # re-entrant cue: the now-key reads S through the same synapses
            rd = beta_scale * nn.functional.softplus(self.now_beta_raw) * torch.einsum("bij,j->bi", self.eff(S), self.now_c)
            d_in = d + (rd * (1 - gn) if self.now_gated else rd)
        Gt = self.comm_gain(z, m, S, gate_fix)
        z1 = self.fast(z, d_in, S, gain, al, G=Gt)
        # 1. prediction error, from S_t before any write
        if self.error == "predict":
            eps = d - torch.einsum("bij,bj->bi", self.eff(S), z)      # input the recurrence did not predict
        else:
            eps = z1 - self.fast(z, torch.zeros_like(d), S, gain, al)     # input perturbation (declared variant)
        # 3. modulators from this step's surprise and activity
        if self.gate != "none":
            kappa = torch.sigmoid(self.kappa_raw)
            abar = (1 - kappa) * abar + kappa * z1 * z1
            if not self.const_m:
                local = torch.einsum("ij,bj->bi", self.A, eps * eps) + eps * eps
                m = self.w_e * local + self.w_h * (abar - self.a_star) + self.b_m
                if self.mod_drive:
                    m = m + self.md_v * d + self.md_u * z
        # 4. write, retention separate from the write gate
        S_prev = S
        upd = torch.zeros(z.shape[0])
        if self.write != "none" and not self.freeze_S:
            if decay:
                S = lam[None, :, None] * S
            if write:
                post = eps if self.write == "delta" else z1
                dS = torch.einsum("bi,bj->bij", post, z) * self.A
                # normalized (NLMS) write: per postsynaptic unit, divide by its own presynaptic energy, so an
                # isolated write with fixed presynaptic activity contracts that unit's error for 0 < eta < 2
                norm = 1.0 + torch.einsum("ij,bj->bi", self.A, z * z)
                rate = self.eta(m)
                if self.gate_floor and rel is not None and self.gate != "none":
                    e1 = nn.functional.softplus(self.eta_raw)
                    rate = torch.maximum(rate, rel[:, None] * e1)
                inc = (rate / norm)[:, :, None] * dS
                if self.tag != "none":
                    if self.tag_gate == "learned":
                        g = torch.sigmoid(self.tg_v * d + self.tg_u * z + self.tg_c)          # (B, N), per unit
                    else:
                        g = (rel if rel is not None else torch.zeros(z.shape[0]))[:, None].expand_as(z)
                    if self.tag == "hebbdir":
                        hz = torch.einsum("bi,bj->bij", z1, z) * self.A
                    else:
                        hz = torch.einsum("bi,bj->bij", z, z) * self.A
                        if self.tag == "anti":
                            hz = -hz
                        elif self.tag == "rand":
                            r = torch.randn_like(hz) * self.A
                            hz = r * (hz.flatten(1).norm(dim=1) / (r.flatten(1).norm(dim=1) + 1e-12))[:, None, None]
                    inc = inc + (nn.functional.softplus(self.tag_eta_raw) * g / norm)[:, :, None] * hz
                if self.now != "none" and now_write:
                    c = self.now_c
                    tgt = z1 if now_target == "z1" else self.fast(z, d, S, gain, al)
                    # gated: error after this step's other increments, so the replacement fraction is exact
                    err = tgt - torch.einsum("bij,j->bi", self.eff(S + inc if self.now_gated else S), c)
                    if self.now_gated:     # exact per-row replacement fraction g * rho
                        rate_n = gn * torch.sigmoid(self.now_rate_raw) / ((self.A * c[None, :]) ** 2).sum(1).clamp_min(1e-6)
                    else:
                        rate_n = nn.functional.softplus(self.now_eta_raw) * gn / (1.0 + (c * c).sum())
                    inc = inc + (rate_n * err)[:, :, None] * c[None, None, :] * self.A
                S = S + inc
                upd = inc.detach().flatten(1).norm(dim=1)
        if self.record and self.trace is not None:
            self.trace.append({"eps": eps.detach(), "m": m.detach(),
                               "S_norm": S.detach().flatten(1).norm(dim=1), "write": upd,
                               "decay_loss": ((S_prev * (1 - lam[None, :, None])).detach().flatten(1).norm(dim=1)
                                              if decay else torch.zeros(z.shape[0]))})
        return z1, S, m, abar

    def forward(self, x, return_state=False, hook=None, think=None):
        """hook(t, state) -> (state, ctrl) runs before step t (input steps, then input-free steps); ctrl is a
        dict with optional keys write/decay. Hooks implement the reset, swap, perturb and freeze interventions."""
        B, T = x.shape
        state = self.init_state(B)
        self._r = torch.zeros(B, len(self.e_i)) if self.comm == "edge_rec" else None    # DFO edge state, per episode
        if self.record:
            self.trace = []
        think = self.think if think is None else think
        zeros = torch.zeros(B, self.N)
        win = (self.oracle_window(x, self.tag_k, shift=self.tag_gate == "shift")
               if ((self.tag != "none" and self.tag_gate != "learned") or self.gate_floor or self.now == "oracle"
                   or self.now_fade is not None) else None)
        for t in range(T + think):
            ctrl = {}
            if hook is not None:
                state, ctrl = hook(t, state)
            if t < T:     # token id >= vocab (NULL) is an input-free step inside the sequence
                xt = x[:, t]
                d = self.E[xt.clamp(max=self.E.shape[0] - 1)] * (xt < self.E.shape[0]).unsqueeze(1).to(zeros.dtype)
            else:
                d = zeros                                  # input-free steps: retrieval through W + S
            if win is not None and "rel" not in ctrl:
                ctrl["rel"] = win[:, t] if t < T else torch.zeros(B)
            state = self.step(state, d, **ctrl)
        y = self.out(state[0])
        return (y, state) if return_state else y

    def slot(self, S):
        """Now-key slot h = ((W + S) * A) c (same interface as rdm.core.Nagare)."""
        return torch.einsum("bij,j->bi", self.eff(S), self.now_c)

    def slot_set(self, S, target):
        Ac = self.A * self.now_c[None, :]
        return S + ((target - self.slot(S)) / (Ac * Ac).sum(1).clamp_min(1e-12))[:, :, None] * Ac[None]

    def effective_params(self) -> int:
        """Trainable parameters that can affect the output: W counts only its live (graph) entries."""
        n = sum(p.numel() for name, p in self.named_parameters() if name != "W")
        return n + int(self.A.sum())


ARMS = {
    "A0": dict(write="none"),
    "A1": dict(write="hebb"),
    "A2": dict(write="delta"),
    "A3s": dict(write="delta", gate="smooth"),
    "A3h": dict(write="delta", gate="step"),
    "A3s_dense": dict(write="delta", gate="smooth", dense=True),
    "A3s_lin": dict(write="delta", gate="smooth", linear=True),
    "A3s_perturb": dict(write="delta", gate="smooth", error="perturb"),
    "A2L": dict(write="delta", leak=0.25),
    "A3sL": dict(write="delta", gate="smooth", leak=0.25),
    "A3hL": dict(write="delta", gate="step", leak=0.25),
    "A0L": dict(write="none", leak=0.25),
    # Sprint 3 (theory §8.1)
    "A3d": dict(write="delta", gate="smooth", mod_drive=True),
    "A2T": dict(write="delta", tag="hebb", tag_gate="oracle"),
    "A2Tdir": dict(write="delta", tag="hebbdir", tag_gate="oracle"),
    "A2Trand": dict(write="delta", tag="rand", tag_gate="oracle"),
    "A2Tshift": dict(write="delta", tag="hebb", tag_gate="shift"),
    "A2Tanti": dict(write="delta", tag="anti", tag_gate="oracle"),
    "A2Tl": dict(write="delta", tag="hebb", tag_gate="learned"),
    "A3sF": dict(write="delta", gate="smooth", gate_floor=True),
    "A2N": dict(write="delta", now="oracle"),
    "A2Nl": dict(write="delta", now="learned"),
    "A2Nshift": dict(write="delta", now="oracle", tag_gate="shift"),     # timing control for A2N
    "A2Nr": dict(write="delta", now="oracle", now_read=True),            # now-binding with its read path
    "A2Nrl": dict(write="delta", now="learned", now_read=True),
    "A2Nrshift": dict(write="delta", now="oracle", now_read=True, tag_gate="shift"),
    # review 4: gated sample-and-hold now-key (one gate opens the write, closes the read; exact per-row overwrite)
    "A2G": dict(write="delta", now="oracle", now_read=True, now_gated=True),
    "A2Gshift": dict(write="delta", now="oracle", now_read=True, now_gated=True, tag_gate="shift"),
    "A2Gl": dict(write="delta", now="learned", now_read=True, now_gated=True),
    # DFO compatibility track (nagare-dfo-v0.2): {ring, 4 populations} x {G = 1, static, D1 edge, D2 recurrent edge}
    "D1A": dict(write="delta", comm="edge"),
    "D2A": dict(write="delta", comm="edge_rec"),
    "D0g": dict(write="delta", comm="static"),
    "P0": dict(write="delta", topology="blocks"),
    "P2": dict(write="delta", topology="blocks", comm="edge_rec"),
    "A2X": dict(write="delta", latch=True),
    "A3sX": dict(write="delta", gate="smooth", latch=True),
    "A0X": dict(write="none", latch=True),
}


FROZEN_CORE = ("W", "a", "b", "w_e", "w_h", "b_m", "md_v", "md_u", "tg_v", "tg_u", "tg_c", "ng_v", "ng_u", "ng_c", "now_c", "now_beta_raw", "now_rate_raw")


def build(arm: str, vocab: int, out: int, units: int = 64, **over) -> Medium:
    """'<ARM>-frozen' (theory §4.6): W, phi's parameters and mu stay at random init; only the encoder, decoder and
    scalar gains (lambda, eta, eta0, w_g, kappa, a_star, tag rate) are trained."""
    frozen = arm.endswith("-frozen")
    m = Medium(vocab, out, units, **{**ARMS[arm.removesuffix("-frozen")], **over})
    if frozen:
        for name, p in m.named_parameters():
            if name in FROZEN_CORE:
                p.requires_grad_(False)
    return m
