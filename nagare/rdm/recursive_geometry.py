"""Experimental input-keyed Nagare query feedback; existing core is untouched.

The step mirrors core.Nagare's input-keyed branch, changing only query creation
and caching the actual previous query for address-consistent delta writes.
See docs/current/Nagare-Recursive-Geometry-Spec.md. No RLS/bilinear/top-k here.
"""
from __future__ import annotations

import torch
from torch import nn

from .core import C_FLOOR, Nagare


class RecursiveNagare(Nagare):
    def __init__(self, vocab, out, units=128, *, geometry="G3", gamma=.5, **kwargs):
        kwargs["key"] = "input"
        if kwargs.get("rls") or kwargs.get("bilinear") or kwargs.get("key_active") or kwargs.get("taps"):
            raise ValueError("first query-feedback arm excludes RLS, bilinear, sparse keys and taps")
        super().__init__(vocab, out, units, **kwargs)
        self.geometry, self.gamma = geometry, gamma
        self.query_left = nn.Parameter(torch.randn(8, units) * .02)
        self.query_right = nn.Parameter(torch.zeros(units, 8))

    def fast_read(self, store, vector):
        return (store * vector[:, self.nb]).sum(-1)

    def query(self, store, drive, query_store=None):
        if self.geometry == "G0" or self.gamma == 0:
            return drive
        if self.geometry == "G1":
            signal = (drive @ self.query_left.T) @ self.query_right.T
        else:
            source = query_store if self.geometry in ("G2", "G4") else store
            if self.geometry == "G4" and source is None:
                source = store  # live first phase; freeze only when the runner supplies a snapshot
            signal = torch.zeros_like(drive) if source is None else self.fast_read(source, drive)
            if self.geometry == "G5":
                signal = signal.roll(17, dims=-1)
        return drive + self.gamma * torch.tanh(signal)

    def rates(self, z, d):
        eta = nn.functional.softplus(self.eta_raw)
        if self.dyn in (True, "eta"):
            eta = eta * torch.sigmoid(d @ self.dw_ev + z @ self.dw_eu + self.dw_eb)[:, None]
        if self.dyn in (True, "lam"):
            shift = (d @ self.dw_lv + z @ self.dw_lu)[:, None]
            lam = torch.sigmoid(self.lam_raw[None] + shift)
        else:
            lam = torch.sigmoid(self.lam_raw)[None]
        return eta, lam

    def trace_step(self, trace, previous_raw, drive, z):
        """Separate-state G2 control; same local delta and retention, raw keys."""
        eta, lam = self.rates(z, drive)
        local = previous_raw[:, self.nb]
        residual = drive - self.fast_read(trace, previous_raw)
        return lam[..., None] * trace + (eta * residual / (1 + local.square().sum(-1)))[..., None] * local

    def step(self, state, d, write=True, decay=True, rel=None, now_read=True,
             now_write=True, d_prev=None, query_store=None):
        z, S, previous_key, _ = state
        previous_key = torch.zeros_like(d) if previous_key is None else previous_key
        q = self.query(S, d, query_store)
        fast = self.fast_read(S, q)
        pred = (self.w_edges() * z[:, self.nb]).sum(-1) + fast
        spred = self.fast_read(S, previous_key)
        d_in, gate = d, None
        if self.now != "none":
            gate = self.gate(z, d, rel, d_prev)
            if now_read:
                read = nn.functional.softplus(self.now_beta_raw) * self.slot(S)
                if self.read_gate:
                    rg = torch.sigmoid(d @ self.rg_v + z @ self.rg_u + self.rg_c)[:, None]
                    read = read * (1 - rg)
                elif self.gated:
                    read = read * (1 - gate)
                d_in = d + read
        z1 = torch.tanh(self.a * z + pred + d_in + self.b)
        residual = d - spred
        eta, lam = self.rates(z, d)
        if decay:
            S = lam[..., None] * S
        if write:
            local = previous_key[:, self.nb]
            inc = (eta * residual / (1 + local.square().sum(-1)))[..., None] * local
            if self.protect:
                cp = self.now_c[self.nb]
                inc = inc - ((inc * cp).sum(-1) / cp.square().sum(-1).clamp_min(C_FLOOR))[..., None] * cp
            if self.now != "none" and now_write:
                cn = self.now_c[self.nb]
                target = z1 if self.recommit == "state" else torch.softmax(self.out(z1), -1) @ self.E[:self.n_val]
                if self.gated:
                    err = target - self.mv(S + inc, self.now_c)
                    rate = gate * torch.sigmoid(self.now_rate_raw) / cn.square().sum(1).clamp_min(C_FLOOR)
                else:
                    err = target - self.mv(S, self.now_c)
                    rate = nn.functional.softplus(self.now_eta_raw) * gate / (1 + self.now_c.square().sum())
                inc = inc + (rate * err)[..., None] * cn
            S = S + inc
        return z1, S, q, None

    def geometry_state_reals(self):
        extra = self.N * self.deg if self.geometry in ("G2", "G4") else 0
        extra += self.N if self.geometry == "G2" else 0
        return super().state_reals() + extra

    def decomposition(self, store, delta, drive):
        """Exact finite terms and analytic directional derivative; G3 only."""
        if self.geometry != "G3":
            raise ValueError("decomposition is defined for shared G3 feedback")
        q0, q1 = self.query(store, drive), self.query(store + delta, drive)
        dq = q1 - q0
        direct = self.fast_read(delta, q0)
        address = self.fast_read(store, dq)
        cross = self.fast_read(delta, dq)
        total = self.fast_read(store + delta, q1) - self.fast_read(store, q0)
        raw = self.fast_read(store, drive)
        jvp = self.gamma * (1 - torch.tanh(raw).square()) * self.fast_read(delta, drive)
        first = direct + self.fast_read(store, jvp)
        return dict(total=total, direct=direct, address=address, cross=cross, first=first, query_jvp=jvp,
                    query_delta=dq, exact_residual=total - direct - address - cross)
