"""Held Present Transformer (HPT) block: a conventional PyTorch reference.

The single machine of brain/UNDERLYING-ANALYSIS.md section 4, built from standard
ML parts:

    S  storage    Gated DeltaNet fast-weight matrix, write gain scaled by surprise
    R  retention  ring buffer of the last w impressions (sliding window)
    H  slots      K latched memory vectors with learned entry (VoH) and release
    o  monitor    per-slot occupancy, age and reliability, fed back into the gates

Readout: one cross-attention from the current impression over [R; H; read(S)],
plus the monitor features, then an MLP. Everything is differentiable (soft gates
in training, hard gates in eval mode).

This is a reference for reading and for smoke tests, not a tuned model. The loop
runs step by step over time for clarity; a production version would use chunked
parallel scans (as in Gated DeltaNet / Mamba kernels).

Lesion flags follow brain/neuropsychology/ai/spec.md (LPH), translated:
    kv_write_off  storage writes disabled (H.M.-type amnesia)
    state_wipe    slots and retention zeroed at a chosen step (K.F.-type)
    gate_open     entry gate forced to 1 (always load: capture)
    gate_stuck    entry gate forced to 0 and release off (never update: perseveration)
    evict_off     release head disabled
    monitor_off   monitor features zeroed before they reach the gates
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class HPTConfig:
    d: int = 64            # model width
    K: int = 4             # held slots
    w: int = 8             # retention window
    n_heads: int = 4       # readout attention heads
    beta0: float = 1.0     # base storage write strength
    gate_temp: float = 0.1 # soft-gate temperature (training)
    tau: float = 0.5       # entry threshold on VoH


@dataclass
class Lesions:
    kv_write_off: bool = False
    state_wipe_at: int | None = None
    gate_open: bool = False
    gate_stuck: bool = False
    evict_off: bool = False
    monitor_off: bool = False


@dataclass
class HPTState:
    S: torch.Tensor        # (B, d, d) storage
    R: torch.Tensor        # (B, w, d) retention, index 0 = newest
    H: torch.Tensor        # (B, K, d) slots
    occ: torch.Tensor      # (B, K) occupancy in [0, 1]
    age: torch.Tensor      # (B, K) steps since load
    trace: dict = field(default_factory=dict)


class HPTBlock(nn.Module):
    def __init__(self, cfg: HPTConfig):
        super().__init__()
        self.cfg = cfg
        d, K = cfg.d, cfg.K
        # storage (Gated DeltaNet)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wa = nn.Linear(d, 1)                  # decay gate alpha
        self.surprise_w = nn.Parameter(torch.tensor(1.0))
        self.surprise_b = nn.Parameter(torch.tensor(0.0))
        # value of holding: scores a candidate (or a held slot) given the current state
        self.voh = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        # release head: reads slot content, age and the current state
        self.release = nn.Sequential(nn.Linear(2 * d + 1, d), nn.GELU(), nn.Linear(d, 1))
        # monitor: per-slot reliability estimate
        self.reliab = nn.Linear(d, 1)
        # readout
        self.attn = nn.MultiheadAttention(d, cfg.n_heads, batch_first=True)
        self.mon_proj = nn.Linear(3 * K, d)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.norm = nn.LayerNorm(d)
        # learned type embeddings so readout knows retention vs slot vs storage
        self.type_emb = nn.Parameter(torch.zeros(3, d))
        self.release_bias = nn.Parameter(torch.tensor(-3.0))  # start biased to hold

    # ----------------------------------------------------------------- state
    def init_state(self, B: int, device=None) -> HPTState:
        c = self.cfg
        z = lambda *s: torch.zeros(*s, device=device)
        return HPTState(S=z(B, c.d, c.d), R=z(B, c.w, c.d), H=z(B, c.K, c.d),
                        occ=z(B, c.K), age=z(B, c.K))

    def _soft_or_hard(self, logits: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits / self.cfg.gate_temp)
        if self.training:
            return p
        return (p > 0.5).float()

    # ----------------------------------------------------------------- one step
    def step(self, x: torch.Tensor, st: HPTState, t: int, les: Lesions,
             override: dict | None = None) -> tuple[torch.Tensor, HPTState]:
        """x: (B, d) impression at time t. override: optional dict for tests,
        keys 'entry' (B,), 'release' (B,K), 'rho_c' (B,), 'rho_slots' (B,K)."""
        c = self.cfg
        override = override or {}
        B, d = x.shape

        if les.state_wipe_at is not None and t == les.state_wipe_at:
            st = HPTState(S=st.S, R=torch.zeros_like(st.R), H=torch.zeros_like(st.H),
                          occ=torch.zeros_like(st.occ), age=torch.zeros_like(st.age))

        # --- retention: shift in the new impression; the item leaving the window is the candidate
        candidate = st.R[:, -1]                                   # commit at the window edge
        R = torch.cat([x.unsqueeze(1), st.R[:, :-1]], dim=1)

        # --- storage: Gated DeltaNet write, gain scaled by surprise (prediction error)
        k = F.normalize(self.Wk(x), dim=-1)
        v = self.Wv(x)
        alpha = torch.sigmoid(self.Wa(x)).unsqueeze(-1)           # (B,1,1)
        pred = torch.einsum("bij,bj->bi", alpha * st.S, k)
        err = v - pred
        surprise = (err ** 2).mean(-1, keepdim=True)              # (B,1)
        beta = c.beta0 * torch.sigmoid(self.surprise_w * surprise + self.surprise_b)
        if les.kv_write_off:
            S = st.S                                              # no decay, no write
        else:
            S = alpha * st.S + torch.einsum("bi,bj->bij", beta * err, k)
        q = F.normalize(self.Wq(x), dim=-1)
        s_read = torch.einsum("bij,bj->bi", S, q)

        # --- monitor (computed from the slots as they stand before this step's changes)
        rel = torch.sigmoid(self.reliab(st.H)).squeeze(-1)        # (B,K)
        mon = torch.cat([st.occ, torch.tanh(st.age / c.w), rel], dim=-1)
        if les.monitor_off:
            mon = torch.zeros_like(mon)
        ctx = x + self.mon_proj(mon)                              # gates see the monitor

        # --- value of holding for the candidate and for each held slot
        rho_c = torch.sigmoid(self.voh(torch.cat([ctx, candidate], -1))).squeeze(-1)
        rho_s = torch.sigmoid(self.voh(torch.cat([ctx.unsqueeze(1).expand(-1, c.K, -1), st.H], -1))).squeeze(-1)
        rho_s = rho_s * st.occ                                    # empty slots have value 0
        rho_c = override.get("rho_c", rho_c)
        rho_s = override.get("rho_slots", rho_s)

        # --- release: its own head, its own decision (Belady / VoH, not a side effect of entry)
        rel_in = torch.cat([ctx.unsqueeze(1).expand(-1, c.K, -1), st.H, st.age.unsqueeze(-1) / c.w], -1)
        r = self._soft_or_hard(self.release(rel_in).squeeze(-1) + self.release_bias)
        if les.evict_off or les.gate_stuck:
            r = torch.zeros_like(r)
        r = override.get("release", r)
        H = st.H * (1 - r).unsqueeze(-1)
        occ = st.occ * (1 - r)
        rho_s = rho_s * (1 - r)

        # --- entry: candidate replaces the weakest slot if its VoH beats max(tau, weakest)
        weakest = torch.softmax(-rho_s / c.gate_temp, dim=-1) if self.training else \
            F.one_hot(rho_s.argmin(-1), c.K).float()
        rho_weak = (weakest * rho_s).sum(-1)
        g = self._soft_or_hard(rho_c - torch.clamp(rho_weak, min=c.tau))
        if les.gate_open:
            g = torch.ones_like(g)
        if les.gate_stuck:
            g = torch.zeros_like(g)
        g = override.get("entry", g)
        load = (g.unsqueeze(-1) * weakest)                        # (B,K) where to write
        L = load.unsqueeze(-1)                                    # latch: exact copy / exact hold at hard g
        H = H * (1 - L) + L * candidate.unsqueeze(1)
        occ = occ + load * (1 - occ)
        age = (st.age + 1) * (1 - load)

        # --- readout over retention, slots and storage read
        mem = torch.cat([R + self.type_emb[0], H + self.type_emb[1],
                         s_read.unsqueeze(1) + self.type_emb[2]], dim=1)
        o, _ = self.attn(self.norm(ctx).unsqueeze(1), mem, mem, need_weights=False)
        y = x + o.squeeze(1)
        y = y + self.mlp(y)

        new = HPTState(S=S, R=R, H=H, occ=occ, age=age,
                       trace={"surprise": surprise.squeeze(-1), "beta": beta.squeeze(-1),
                              "rho_c": rho_c, "rho_slots": rho_s, "entry": g, "release": r,
                              "reliability": rel})
        return y, new

    def forward(self, xs: torch.Tensor, les: Lesions | None = None,
                state: HPTState | None = None, overrides: dict[int, dict] | None = None):
        """xs: (B, T, d). Returns outputs (B, T, d), final state, per-step traces."""
        les = les or Lesions()
        B, T, _ = xs.shape
        st = state or self.init_state(B, xs.device)
        ys, traces = [], []
        for t in range(T):
            y, st = self.step(xs[:, t], st, t, les, (overrides or {}).get(t))
            ys.append(y)
            traces.append(st.trace)
        return torch.stack(ys, 1), st, traces


class HPTModel(nn.Module):
    """Token model: embedding -> HPT block -> LM head. Enough for toy tasks."""

    def __init__(self, vocab: int, cfg: HPTConfig):
        super().__init__()
        self.emb = nn.Embedding(vocab, cfg.d)
        self.block = HPTBlock(cfg)
        self.head = nn.Linear(cfg.d, vocab)

    def forward(self, tokens: torch.Tensor, les: Lesions | None = None):
        y, st, tr = self.block(self.emb(tokens), les)
        return self.head(y), st, tr
