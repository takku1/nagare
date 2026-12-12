"""Nagare core (RDM-01b): the design the data kept, on sparse edges. Theory §4.4, §12; STATUS 2026-12-10.

What stays, and why (all [DEV], seeds 100-102):
    * the delta write into fast synapses S, NLMS-normalized per row      binds 1.000 at P = 8; the write rule does the work
    * the now-key: re-store the current item under a learned pattern c and read it back through the same synapses
                                                                          the only lever that moved selection off 1/P
    * one learned, content-free gate per sample (optionally "gated": the gate opens an exact per-row overwrite and
      closes the read, i.e. sample-and-hold)                              release needs the read off while writing
    * oracle fading is a training protocol (rdm/protocol.py), never part of the model: evaluation sees no oracle
What is gone, and why: surprise gates (block holding writes), retrieval tags (= random timing), leak/latch (fail
binding), DFO edge gates and populations (causally inert: clamping G = 1 changes nothing). Those arms stay
reproducible in rdm/medium.py, which remains the reference implementation.

Optimization: S lives on the E = N * deg edges as a (B, N, deg) tensor, never as a dense (B, N, N) matrix.
For N = 64, deg = 8 this is 8x less state and transmission work than medium.py. Parameter names match
medium.Medium, so a Medium state dict of arm A2 / A2Nrl / A2Gl loads here, and tests/test_core.py checks the
two produce the same outputs and gradients.

State per sequence: z (N), S (N * deg), previous drive (N) for input-keyed arms,
and inverse-curvature matrices (N * deg^2) for the experimental N8 arms.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from rdm.medium import Medium, _StepSTE, block_graph, ring_graph

# RLS prior P_0 = I / delta: small delta makes the row solve exact least squares (ridge bias ~delta), first gain ~a/|a|^2.
RLS_DELTA = 0.01
# Floor on the per-row now-pattern energy sum_{k in N(i)} c_k^2. The slot change per row is exactly g rho err_i at any
# norm, but the synapse change scales as 1 / ||c_N(i)||, so a vanishing row would write unboundedly large S entries
# (crosstalk into stored pairs). Trained rows have >= 0.026 (12 checkpoints), so the floor never binds in practice.
C_FLOOR = 1e-2


class Nagare(nn.Module):
    def __init__(self, vocab: int, out: int, units: int = 64, *, degree: int = 8, now: str = "learned",
                 gated: bool = True, topology: str = "ring", w_scale: float = 0.5, lam_init: float = 0.999,
                 eta_init: float = 0.5, tag_k: int = 4, hard: bool = False,
                 recommit: str = "state", taps: int = 0, protect: bool = False,
                 dyn: bool | str = False, key: str = "state", bilinear: int = 0, read_gate: bool = False,
                 key_active: int = 0, rls: bool = False):
        super().__init__()
        assert now in ("none", "oracle", "learned")
        N = units
        if topology == "blocks":
            A = block_graph(N)
        elif topology == "random":     # constant in-degree, self plus degree-1 random sources: diameter ~ log N / log d
            A = torch.zeros(N, N)
            for i in range(N):
                others = torch.randperm(N - 1)[: degree - 1]
                others = others + (others >= i).long()
                A[i, i] = 1.0
                A[i, others] = 1.0
        else:
            A = ring_graph(N, degree)
        nb = torch.stack([row.nonzero().squeeze(1) for row in A])          # (N, deg), sorted, same order as A
        assert nb.shape == (N, degree), "core needs a constant in-degree graph"
        self.N, self.deg, self.now, self.gated, self.tag_k = N, degree, now, gated and now != "none", tag_k
        assert recommit in ("state", "symbol")
        # recommit "symbol" (N3): the slot is written with the value embedding the readout predicts, E_val^T softmax(U z),
        # so every intermediate lands in the code of a stored value (intermediate transplant: the raw-state code is
        # operator-specific). A designed clean-up through the decoder: counts against H4, reported as such.
        self.recommit, self.n_val = recommit, out
        # taps (N2t): the gate also reads the drive of the last 	aps steps (a delay line of its own input). The gate must
        # fire a fixed lag after the QUERY token, when its current inputs no longer contain it; untaught gates fail on 2 of 3
        # seeds. With the delay line the cue is a linear feature, so the gate can be found without a teacher.
        self.taps = taps
        # protect (diagnostic, N1p / N1sp): the ordinary write is projected per row off the now-pattern, so it cannot
        # move the slot: (inc_i - (inc_i . c_i / |c_i|^2) c_i) . c_i = 0. Isolates ordinary-write interference with the
        # held item from the slot write and retention. A designed protection; not part of the reference law.
        self.protect = protect and now != "none"
        # dyn (N4): the ordinary write's rate and retention depend on the current drive and activity, per step:
        #   eta_t = eta * sigma(w_e . d_t + u_e . z_t + b_e),  lambda_{t,i} = sigma(lam_raw_i + w_l . d_t + u_l . z_t).
        # Measured motivation: a state-matched Gated DeltaNet, whose decay a_t and write strength b_t are input-dependent,
        # is perfect on selection and release with no teacher; N1s has constant eta and lambda and needs a teacher.
        # Initialised so that eta_t ~ eta and lambda_t = lambda (N4 starts as N1s).
        self.dyn = dyn
        # key "input" (N5): the fast synapses are keyed by the input drive, not by the recurrent state.
        #   read  f_t = (S_t . A) d_t      write  S += eta (d_t - (S . A) d_{t-1}) d_{t-1}^T / (1 + |d_{t-1,N(i)}|^2)
        # i.e. a delta rule on input transitions (previous token -> current token), queried by the current token.
        # Measured motivation: on MQAR the state-keyed medium recalls 0.10-0.15 while token-keyed fast weights (Gated
        # DeltaNet, whose keys come from a short convolution over recent tokens) recall 1.00: a recurrent-state key
        # differs between storage and query because the history differs. W stays on the recurrent state.
        assert key in ("state", "input")
        self.key = key
        # key_active a (N7, theory D7): the fast store's key is a sparse code of the drive, the a largest |d_j| kept and
        # the rest zeroed (dentate-gyrus / mushroom-body sparse coding, ~2-5% active). A row is read and written only
        # for tokens whose active units fall in its neighbourhood, so its load drops from P to about P*a*k/N and the
        # per-row rank limit (D6) binds at P ~ N/a instead of P ~ k. Values (the delta target d_t) stay dense.
        self.key_active = key_active if key == "input" else 0
        # rls (N8, theory D8; proposal A of nagare-research-directions.md): replace the per-row NLMS write with classical
        # recursive least squares on the row's local key, P_i = (sum a a^T + delta I)^-1, no forgetting in P (retention of S
        # stays lambda). First write is a full-correction normalized step; later writes are decorrelated, so a row holds k transitions
        # approximately in the unmodified, well-conditioned small-ridge case. The actual gate/retention/NOW modifications
        # break the classical batch-LS equivalence (theory D8-D9). Costs N*deg^2 extra state reals.
        self.rls = rls and key == "input"
        # bilinear r (N6): a rank-r multiplicative term in the activity update, Q[(P_h hbar_t) * (P_d d_t)], where hbar_t is
        # the read slot (the recommitted symbol). With symbol recommit the slot is a code of one of |V| symbols, so the
        # update is a learned table T(state symbol, input) -> next symbol; an additive tanh update cannot express a
        # group table in one step, a bilinear one can (rank >= the table's). Derivation (theory D5): if T is right on
        # every (symbol, input) pair, recommit makes the state exact after every step, so it is right at every length.
        # read_gate (N6): the read has its own gate g^r, so the state can be read and rewritten in the same step (a state
        # machine needs both; the sample-and-hold gate closes the read whenever it writes).
        self.bilinear, self.read_gate = bilinear, read_gate and now == "learned"
        self.hard = hard          # N2: binary gate forward (exact latch), sigmoid gradient backward (straight-through)
        self.register_buffer("A", A)
        self.register_buffer("nb", nb)
        self.now_fade = None
        deg = float(degree)
        self.E = nn.Parameter(torch.randn(vocab, N) / math.sqrt(N) * 2.0)
        self.W = nn.Parameter(torch.randn(N, N) * w_scale / math.sqrt(deg))   # only W[i, nb[i]] is live
        self.a = nn.Parameter(torch.full((N,), 0.5))
        self.b = nn.Parameter(torch.zeros(N))
        self.lam_raw = nn.Parameter(torch.full((N,), math.log(lam_init / (1 - lam_init))))
        self.eta_raw = nn.Parameter(torch.tensor(math.log(math.expm1(eta_init))))
        if now != "none":
            self.now_c = nn.Parameter(torch.randn(N) / math.sqrt(N) * 2.0)
            self.now_eta_raw = nn.Parameter(torch.tensor(0.5))
            self.now_beta_raw = nn.Parameter(torch.tensor(0.0))
            if self.gated:
                self.now_rate_raw = nn.Parameter(torch.tensor(3.0))
            if now == "learned":
                self.ng_v = nn.Parameter(torch.zeros(N)); self.ng_u = nn.Parameter(torch.zeros(N))
                self.ng_c = nn.Parameter(torch.tensor(-2.0))
                if taps:
                    self.ng_w = nn.Parameter(torch.zeros(taps, N))
        if bilinear:
            r = bilinear
            self.bl_h = nn.Parameter(torch.randn(r, N) / math.sqrt(N))
            self.bl_d = nn.Parameter(torch.randn(r, N) / math.sqrt(N))
            self.bl_o = nn.Parameter(torch.zeros(N, r))
        if self.read_gate:
            self.rg_v = nn.Parameter(torch.zeros(N)); self.rg_u = nn.Parameter(torch.zeros(N))
            self.rg_c = nn.Parameter(torch.tensor(-2.0))
        if dyn:
            self.dw_ev = nn.Parameter(torch.zeros(N)); self.dw_eu = nn.Parameter(torch.zeros(N))
            self.dw_eb = nn.Parameter(torch.tensor(4.0))
            self.dw_lv = nn.Parameter(torch.zeros(N)); self.dw_lu = nn.Parameter(torch.zeros(N))
        self.out = nn.Linear(N, out)

    # -- edge algebra -------------------------------------------------------------------------
    def w_edges(self):
        return self.W[torch.arange(self.N, device=self.W.device)[:, None], self.nb]  # (N, deg)

    def mv(self, S, v):
        """((W + S) * A) v for v of shape (B, N) or (N,): sparse, per row over its deg neighbours."""
        M = self.w_edges() + S                                                 # (B, N, deg)
        vv = v[:, self.nb] if v.dim() == 2 else v[self.nb]
        return (M * vv).sum(-1)

    def slot(self, S):
        """The now-key slot h = ((W + S) * A) c."""
        return self.mv(S, self.now_c)

    def slot_set(self, S, target):
        """Move each row of S along c on its edges so slot(S) == target exactly (presence transplant)."""
        cn = self.now_c[self.nb]                                               # (N, deg)
        return S + ((target - self.slot(S)) / (cn * cn).sum(1).clamp_min(C_FLOOR))[..., None] * cn

    def gate(self, z, d, rel, d_prev=None):
        if self.now == "oracle":
            g = rel if rel is not None else z.new_zeros(z.shape[0])
            return g[:, None].expand_as(z)
        if self.gated:
            logit = d @ self.ng_v + z @ self.ng_u + self.ng_c
            if self.taps and d_prev is not None:
                logit = logit + torch.einsum("kbn,kn->b", d_prev, self.ng_w)
            g = (_StepSTE.apply(logit) if self.hard else torch.sigmoid(logit))[:, None].expand_as(z)
        else:
            g = torch.sigmoid(self.ng_v * d + self.ng_u * z + self.ng_c)
        if self.now_fade is not None and rel is not None:                     # training-only teacher
            g = (1 - self.now_fade) * rel[:, None].expand_as(z) + self.now_fade * g
        return g

    # -- dynamics -----------------------------------------------------------------------------
    def _sparse(self, v):
        """Keep the key_active largest |v_j| per sequence, zero the rest (straight-through on the kept values)."""
        idx = v.abs().topk(self.key_active, -1).indices
        return v * torch.zeros_like(v).scatter_(-1, idx, 1.0)

    def init_state(self, B):
        return self.E.new_zeros(B, self.N), self.E.new_zeros(B, self.N, self.deg), None, None

    def step(self, state, d, write: bool = True, decay: bool = True, rel=None, now_read: bool = True,
             now_write: bool = True, d_prev=None):
        z, S, dp, Pm = state
        if self.key == "input":
            dp = torch.zeros_like(d) if dp is None else dp                  # previous drive d_{t-1}
            kd, kdp = (self._sparse(d), self._sparse(dp)) if self.key_active else (d, dp)
            fast = (S * kd[:, self.nb]).sum(-1)                              # current token queries the fast store
            pred = (self.w_edges() * z[:, self.nb]).sum(-1) + fast
            spred = (S * kdp[:, self.nb]).sum(-1)                            # what the store predicts from d_{t-1}
        else:
            pred = self.mv(S, z)                                               # what the synapses predict
        d_in, g = d, None
        if self.now != "none":
            g = self.gate(z, d, rel, d_prev)
            if now_read:
                rd = nn.functional.softplus(self.now_beta_raw) * self.slot(S)
                if self.read_gate:
                    gr = torch.sigmoid(d @ self.rg_v + z @ self.rg_u + self.rg_c)[:, None]
                    rd = rd * (1 - gr)
                elif self.gated:
                    rd = rd * (1 - g)
                d_in = d + rd
                if self.bilinear:
                    d_in = d_in + ((rd @ self.bl_h.T) * (d @ self.bl_d.T)) @ self.bl_o.T
        z1 = torch.tanh(self.a * z + pred + d_in + self.b)
        eps = d - (spred if self.key == "input" else pred)
        if decay:
            if self.dyn in (True, "lam"):
                shift = (d @ self.dw_lv + z @ self.dw_lu)[:, None]
                S = torch.sigmoid(self.lam_raw[None, :] + shift)[..., None] * S
            else:
                S = torch.sigmoid(self.lam_raw)[None, :, None] * S
        if write:
            zn = (kdp if self.key == "input" else z)[:, self.nb]                # (B, N, deg) presynaptic
            norm = 1.0 + (zn * zn).sum(-1)
            if self.rls:
                if Pm is None:
                    Pm = torch.eye(self.deg, dtype=zn.dtype, device=zn.device).expand(zn.shape[0], self.N, self.deg, self.deg) / RLS_DELTA
                Pa = (Pm @ zn[..., None]).squeeze(-1)                       # P_i a_i
                gk = Pa / (1.0 + (zn * Pa).sum(-1))[..., None]               # RLS gain
                inc = eps[..., None] * gk
                Pm = Pm - gk[..., None] * Pa[..., None, :]
            else:
                inc = (nn.functional.softplus(self.eta_raw) * eps / norm)[..., None] * zn
            if self.dyn in (True, "eta"):
                inc = torch.sigmoid(d @ self.dw_ev + z @ self.dw_eu + self.dw_eb)[:, None, None] * inc
            if self.protect:
                cp = self.now_c[self.nb]
                inc = inc - ((inc * cp).sum(-1) / (cp * cp).sum(-1).clamp_min(C_FLOOR))[..., None] * cp
            if self.now != "none" and now_write:
                cn = self.now_c[self.nb]
                tgt = z1 if self.recommit == "state" else torch.softmax(self.out(z1), -1) @ self.E[:self.n_val]
                if self.gated:      # exact per-row replacement fraction g * rho, error after this step's increment
                    err = tgt - self.mv(S + inc, self.now_c)
                    rate = g * torch.sigmoid(self.now_rate_raw) / (cn * cn).sum(1).clamp_min(C_FLOOR)
                else:
                    err = tgt - self.mv(S, self.now_c)
                    rate = nn.functional.softplus(self.now_eta_raw) * g / (1.0 + (self.now_c ** 2).sum())
                inc = inc + (rate * err)[..., None] * cn
            S = S + inc
        return z1, S, (d if self.key == "input" else None), Pm

    def forward(self, x, return_state=False, hook=None, think: int = 1):
        B, T = x.shape
        state = self.init_state(B)
        zeros = self.E.new_zeros(B, self.N)
        win = (Medium.oracle_window(x.cpu(), self.tag_k).to(x.device)
               if self.now == "oracle" or self.now_fade is not None else None)
        V = self.E.shape[0]
        hist = [zeros] * self.taps                    # drive delay line for the gate (taps arms only)
        for t in range(T + think):
            ctrl = {}
            if hook is not None:
                state, ctrl = hook(t, state)
            if t < T:
                xt = x[:, t]
                d = self.E[xt.clamp(max=V - 1)] * (xt < V).unsqueeze(1).to(zeros.dtype)
            else:
                d = zeros
            if win is not None and "rel" not in ctrl:
                ctrl["rel"] = win[:, t] if t < T else zeros[:, 0]
            if self.taps:
                ctrl["d_prev"] = torch.stack(hist)
                hist = [d] + hist[:-1]
            state = self.step(state, d, **ctrl)
        y = self.out(state[0])
        return (y, state) if return_state else y

    def forward_seq(self, x):
        """Logits after every input token (token-tagging benchmarks: MQAR, group word problems). Step t reads x_t and
        the readout of z_{t+1} is the prediction at position t. No teacher, no think step."""
        B, T = x.shape
        state = self.init_state(B)
        zeros = self.E.new_zeros(B, self.N)
        V = self.E.shape[0]
        hist = [zeros] * self.taps
        ys = []
        for t in range(T):
            xt = x[:, t]
            d = self.E[xt.clamp(max=V - 1)] * (xt < V).unsqueeze(1).to(zeros.dtype)
            ctrl = {}
            if self.taps:
                ctrl["d_prev"] = torch.stack(hist)
                hist = [d] + hist[:-1]
            state = self.step(state, d, **ctrl)
            ys.append(self.out(state[0]))
        return torch.stack(ys, 1)

    # -- accounting (rdm.probes.compute) ------------------------------------------------------
    def effective_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if n != "W") + self.N * self.deg

    def stability(self) -> dict:
        """Checks of the law's stated ranges: NLMS contraction needs 0 < eta < 2; rho in (0, 1]; row energy of c."""
        sp = nn.functional.softplus
        r = dict(eta=float(sp(self.eta_raw).detach()), lam_min=float(torch.sigmoid(self.lam_raw).min().detach()))
        if self.now != "none":
            r["c_row_sq_min"] = float((self.now_c[self.nb] ** 2).sum(1).min())
            r["beta"] = float(sp(self.now_beta_raw))
            if self.gated:
                r["rho"] = float(torch.sigmoid(self.now_rate_raw))
        r["contracts"] = 0.0 < r["eta"] < 2.0
        return r

    def flops_per_step(self) -> int:
        """Analytic FLOPs per input step per sequence (multiply and add each count 1), excluding the readout.
        E = N * deg edges. A sparse matvec ((W+S) * A) v costs 3E: E adds for W+S, E multiplies, E adds."""
        N, E = self.N, self.N * self.deg
        mv = 3 * E
        if self.key == "input":
            f = 2 * E + 2 * E + 2 * E   # W z, S d_t (current read) and S d_{t-1} (store prediction): 2E each
        else:
            f = mv                      # prediction (W+S) z
        if self.dyn:
            f += 4 * N + 4 + N + 2 * E  # eta gate (two dots + sigmoid), lambda shift (two dots) + N sigmoids, scale inc
        if self.recommit == "symbol" and self.now != "none":
            f += 2 * N * self.n_val + 3 * self.n_val   # readout U z1, softmax, E_val^T p
        if self.bilinear:
            f += 3 * 2 * N * self.bilinear + self.bilinear
        f += 8 * N                      # z1 = tanh(a z + pred + d + b): ~5 elementwise ops + tanh (counted 3)
        f += N                          # eps
        f += E                          # retention lambda * S
        f += 3 * E + 4 * N              # main write: zn^2 and row sum (2E), norm and rate (4N), outer product (E)
        f += E                          # S += inc
        if self.rls:
            f += 5 * N * self.deg * self.deg   # P a (2Nk^2), rank-one P update (3Nk^2)
        if self.now != "none":
            f += mv + 3 * N             # slot read and beta (1 - g) h into the drive
            f += 4 * N + 4              # gate: two length-N dot products + sigmoid
            f += (E + mv if self.gated else mv) + N   # slot error after (gated) / before the main increment
            f += 2 * E + 3 * N          # per-row c norm (2E), rate, rate * err (3N)
            f += 2 * E                  # outer product with c, add to inc
        return f

    def state_reals(self) -> int:
        # activity z, fast synapses S, and for the input key the previous drive d_{t-1} (N reals)
        return (self.N + self.N * self.deg + (self.N if self.key == "input" else 0)
                + (self.N * self.deg * self.deg if self.rls else 0))

    def load_medium(self, sd):
        """Load a medium.Medium state dict (arms A2 / A2Nrl / A2Gl); extra buffers are ignored."""
        own = self.state_dict()
        miss = [k for k in own if k not in sd and k not in ("nb",)]
        assert not miss, f"medium checkpoint lacks {miss}"
        self.load_state_dict({k: (sd[k] if k in sd else own[k]) for k in own})
        return self


# Arm registry for the core. Names say what the arm is; the medium.py name it reproduces is in the comment.
CORE_ARMS = {
    "N0": dict(now="none"),                          # A2: delta write only (reference)
    "N1": dict(now="learned", gated=True),           # A2Gl: learned gate, sample-and-hold   (lead)
    "N1u": dict(now="learned", gated=False),         # A2Nrl: learned gate, read always on
    "N2": dict(now="learned", gated=True, hard=True),        # N1 with a binary (latch) gate: release + hold exact
    "N3": dict(now="learned", gated=True, hard=True, recommit="symbol"),   # N2 + symbolic recommit
    "N1s": dict(now="learned", gated=True, recommit="symbol"),   # N1 + symbolic recommit (isolates it from the hard gate)
    "N2t": dict(now="learned", gated=True, hard=True, taps=3),    # N2 + 3-step drive delay line in the gate
    "N3t": dict(now="learned", gated=True, hard=True, recommit="symbol", taps=3),
    "N1st": dict(now="learned", gated=True, recommit="symbol", taps=2),   # N1s + gate reads the last 2 drives
    "N1p": dict(now="learned", gated=True, protect=True),                   # diagnostic: ordinary writes off c
    "N1sp": dict(now="learned", gated=True, recommit="symbol", protect=True),
    "N4": dict(now="learned", gated=True, recommit="symbol", dyn=True),   # N1s + input-gated plasticity
    "N0d": dict(now="none", dyn=True),                                         # A2 + input-gated plasticity
    "N5": dict(now="learned", gated=True, recommit="symbol", dyn=True, key="input", topology="random"),
    "N5r": dict(now="learned", gated=True, recommit="symbol", dyn=True, topology="random"),   # topology only
    "N5k": dict(now="learned", gated=True, recommit="symbol", dyn=True, key="input"),         # input key + input-gated plasticity (N4 + key)
    "N1k": dict(now="learned", gated=True, recommit="symbol", key="input"),
    "N7": dict(now="learned", gated=True, recommit="symbol", dyn=True, key="input", key_active=4),   # N5k + sparse key (D7)
    "N7a2": dict(now="learned", gated=True, recommit="symbol", dyn=True, key="input", key_active=2),
    "N7a8": dict(now="learned", gated=True, recommit="symbol", dyn=True, key="input", key_active=8),
    "N8": dict(now="learned", gated=True, recommit="symbol", dyn=True, key="input", rls=True),   # N5k + RLS write (D8)
    "N8s": dict(now="learned", gated=True, recommit="symbol", dyn=True, key="input", rls=True, key_active=4),  # + sparse key
    "N5ke": dict(now="learned", gated=True, recommit="symbol", dyn="eta", key="input"),   # key + input-gated write rate only
    "N5kl": dict(now="learned", gated=True, recommit="symbol", dyn="lam", key="input"),   # key + input-gated retention only
    "N6": dict(now="learned", gated=True, recommit="symbol", dyn=True, key="input", topology="random",
               bilinear=64, read_gate=True),            # N5 + bilinear state x input transition + own read gate
    "N6s": dict(now="learned", gated=True, recommit="symbol", bilinear=64, read_gate=True),  # N1s + D5 only
    "N1o": dict(now="oracle", gated=True),           # A2G: oracle gate (ceiling / teacher check, never a result)
    "N0b": dict(now="none", topology="blocks"),      # P0: 4 populations, ungated
    "N1b": dict(now="learned", gated=True, topology="blocks"),   # RDM-02 topology with the now-key
}


def build_core(arm: str, vocab: int, out: int, units: int = 64, **over) -> Nagare:
    return Nagare(vocab, out, units, **{**CORE_ARMS[arm], **over})
