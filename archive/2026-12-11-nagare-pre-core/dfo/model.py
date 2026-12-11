"""DFO standalone track (nagare-dfo spec §01-§03): every arm in the registry is one configuration of DFO.

Edge-indexed state: z (B,N), S (B,E), r (B,E), m (B,N). Edge e is (receiver i_e, sender j_e).
One synchronous step from the pre-update tuple X = (z, S, m, r):
    M = W + S;  d = tanh(B u);  eps_i = d_i - sum_j M_ij z_j                         (ungated prediction error)
    G = arm gain (budget-normalized per receiver when a budget is set);  C = M * G
    a_i = sum_j C_ij z_j + (B u)_i + b^z_i;  z' = (1 - alpha) z + alpha tanh(a)
    r'  = (1 - beta) r + beta f(xi)                                                    (D2+)
    m'  = (1 - gamma) m + gamma tanh(k1 z + k2 eps^2 + k3 m + k4 mean_N(i) m + k5)    (D4+)
    S'  = clip(lam S + eta_i p_ij eps_i z_j / (1 + sum_{k in N(i)} z_k^2), -2, 2),  eta_i = eta_max sigma(a_eta m_i + b_eta)
Padding steps (mask 0) leave every state unchanged. Torch only; no project imports.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from torch import nn

from .graph import Graph, random_graph
from .tasks import U_DIM

TIMESCALE_SEED = 314160


@dataclass(frozen=True)
class ArmConfig:
    gain: str = "one"            # zero | one | const | mlp | rec | static
    const: float = 1.0           # gain value for gain="const"
    budget: float | None = None  # per-receiver radial budget B^g (None = off)
    pad7: bool = False           # D1 with a seven-input MLP whose last input is 0
    s_off: bool = False          # D-2: S = 0 permanently
    node_mod: str = "none"       # none | local | global
    hetero: tuple = ()           # subset of ("alpha", "beta", "gamma"), seeded log-uniform draws
    hetero_mean: bool = False    # homogeneous control at the arithmetic mean of the same draws
    perm: str = "one"            # one | learned | fixed | zero
    lam: float = 0.99
    write_mask: str = "all"      # all | input (write only on steps with nonzero input)
    note: str = ""


_D4 = dict(gain="rec", node_mod="local")
ARMS: dict[str, ArmConfig] = {
    "D-2": ArmConfig(gain="one", s_off=True, note="persistent W only"),
    "D-1": ArmConfig(gain="zero", note="S evolves, no edge transmission"),
    "D0": ArmConfig(gain="one", note="G = 1"),
    "D0-half": ArmConfig(gain="const", const=0.5, note="G = 0.5: matches D1/D2 initial gain"),
    "D0-budget": ArmConfig(gain="one", budget=4.0, note="G = min(1, B/8) via the budget operator; sweep B"),
    "D0-mean": ArmConfig(gain="const", const=0.5, note="G = realized mean D2 gain, calibrated on development"),
    "D0-input": ArmConfig(gain="one", write_mask="input", note="input-presence write mask"),
    "D1": ArmConfig(gain="mlp", note="stateless 6-input edge MLP"),
    "D1-pad": ArmConfig(gain="mlp", pad7=True, note="7-input MLP, last input 0: parameter-allocation control"),
    "D2": ArmConfig(gain="rec", note="recurrent edge gates"),
    "D2-static": ArmConfig(gain="static", note="learned constant per-edge gain, sigma(theta), theta_0 = 0"),
    "D3": ArmConfig(gain="rec", budget=4.0, note="D2 + per-receiver radial budget; sweep B"),
    "D4": ArmConfig(**_D4, note="D2 + local node regulation"),
    "D4-global": ArmConfig(gain="rec", node_mod="global", note="nonlocal mean control"),
    "D5": ArmConfig(**_D4, hetero=("alpha", "beta", "gamma"), note="D4 + heterogeneous timescales"),
    "D5-alpha": ArmConfig(**_D4, hetero=("alpha",)),
    "D5-beta": ArmConfig(**_D4, hetero=("beta",)),
    "D5-gamma": ArmConfig(**_D4, hetero=("gamma",)),
    "D5-mean": ArmConfig(**_D4, hetero=("alpha", "beta", "gamma"), hetero_mean=True, note="homogeneous at draw means"),
    "D6": ArmConfig(**_D4, perm="learned", note="D4 + learned write permission"),
    "D6-fixp": ArmConfig(**_D4, perm="fixed", note="primary D6 control: p = sigma(4)"),
    "D6-p1": ArmConfig(**_D4, perm="one", note="secondary D6 control: p = 1 (identical to D4)"),
    "D6-p0": ArmConfig(**_D4, perm="zero", note="write freeze, decay continues"),
    "D6-l1p0": ArmConfig(**_D4, perm="zero", lam=1.0, note="exact trace freeze"),
}


def timescale_draws(N: int, E: int, seed: int = TIMESCALE_SEED):
    """Fixed log-uniform draws shared across training seeds: alpha in [0.25,1], beta in [0.125,0.5], gamma in [1/16,1/4]."""
    rng = np.random.Generator(np.random.PCG64(seed))
    lu = lambda lo, hi, n: np.exp(rng.uniform(np.log(lo), np.log(hi), n)).astype(np.float32)
    return lu(0.25, 1.0, N), lu(0.125, 0.5, E), lu(0.0625, 0.25, N)


class EdgeMLP(nn.Module):
    """f(xi) = 4 tanh(w2^T tanh(W1 xi + b1) + b2): width 8, Xavier first layer, final weights SD 0.01, zero biases."""

    def __init__(self, n_in: int, width: int = 8):
        super().__init__()
        self.l1 = nn.Linear(n_in, width)
        self.l2 = nn.Linear(width, 1)
        nn.init.xavier_uniform_(self.l1.weight); nn.init.zeros_(self.l1.bias)
        nn.init.normal_(self.l2.weight, std=0.01); nn.init.zeros_(self.l2.bias)

    def forward(self, xi):
        return 4 * torch.tanh(self.l2(torch.tanh(self.l1(xi))).squeeze(-1))


@dataclass
class Diag:
    steps: int = 0
    clip_hits: float = 0.0
    budget_active: float = 0.0
    tanh_sat: float = 0.0
    gate_sat: float = 0.0
    extra: dict = field(default_factory=dict)


class DFO(nn.Module):
    def __init__(self, arm: str | ArmConfig = "D0", graph: Graph | None = None, n_out: int = 16, **over):
        super().__init__()
        cfg = ARMS[arm] if isinstance(arm, str) else arm
        self.cfg = cfg = replace(cfg, **over) if over else cfg
        self.graph = g = graph or random_graph()
        N, E = g.N, g.E
        self.N, self.E = N, E
        self.register_buffer("recv", torch.as_tensor(g.edges[:, 0]))
        self.register_buffer("send", torch.as_tensor(g.edges[:, 1]))
        deg = torch.zeros(N).index_add(0, self.recv, torch.ones(E))
        self.register_buffer("deg", deg)
        self.Bin = nn.Linear(U_DIM, N, bias=False); nn.init.xavier_uniform_(self.Bin.weight)
        self.bz = nn.Parameter(torch.zeros(N))
        self.W = nn.Parameter(torch.randn(E) * 0.5 / math.sqrt(8))
        self.Dout = nn.Linear(N, n_out); nn.init.xavier_uniform_(self.Dout.weight); nn.init.zeros_(self.Dout.bias)
        if cfg.gain == "mlp":
            self.gate = EdgeMLP(7 if cfg.pad7 else 6)
        elif cfg.gain == "rec":
            self.gate = EdgeMLP(7)
        elif cfg.gain == "static":
            self.theta = nn.Parameter(torch.zeros(E))
        if cfg.node_mod != "none":
            self.kappa = nn.Parameter(torch.tensor([0.1, 0.1, 0.1, 0.1, 0.0]))
            self.eta_ab = nn.Parameter(torch.zeros(2))           # a_eta, b_eta: eta starts at 0.5
        if cfg.perm == "learned":
            self.pv = nn.Parameter(torch.zeros(7))
            self.pc = nn.Parameter(torch.tensor(4.0))
        al, be, ga = torch.ones(N), torch.full((E,), 0.5), torch.full((N,), 0.25)
        if cfg.hetero:
            da, db, dg = (torch.as_tensor(x) for x in timescale_draws(N, E))
            pick = lambda d: torch.full_like(d, float(d.mean())) if cfg.hetero_mean else d
            if "alpha" in cfg.hetero: al = pick(da)
            if "beta" in cfg.hetero: be = pick(db)
            if "gamma" in cfg.hetero: ga = pick(dg)
        self.register_buffer("alpha", al); self.register_buffer("beta", be); self.register_buffer("gamma", ga)
        self.diag = None

    # -- accounting ------------------------------------------------------------------------------------------
    def evolving_scalars(self) -> int:
        c = self.cfg
        return (self.N + (0 if c.s_off else self.E) + (self.E if c.gain == "rec" else 0)
                + (self.N if c.node_mod != "none" else 0))

    def gate_params(self) -> int:
        return sum(p.numel() for p in self.gate.parameters()) if hasattr(self, "gate") else 0

    # -- pieces ----------------------------------------------------------------------------------------------
    def _rowsum(self, v):                     # (B,E) -> (B,N) sum over incoming edges of each receiver
        return torch.zeros(v.shape[0], self.N, dtype=v.dtype).index_add(1, self.recv, v)

    def budget(self, g_raw, Bg):
        """g_ij = g~_ij / max(1, sum_{j' in N(i)} g~_ij' / B^g_i): radial, per receiver, incoming edges only."""
        den = torch.maximum(torch.ones(()), self._rowsum(g_raw) / Bg)
        if self.diag is not None:
            self.diag.budget_active += float((den > 1).float().mean())
        return g_raw / den[:, self.recv]

    def xi(self, z, m, M, r):
        zi, zj = z[:, self.recv], z[:, self.send]
        return torch.stack([zi, zj, m[:, self.recv], m[:, self.send], M, zi * zj, r], -1)

    def gain(self, xi_full, r):
        c, B = self.cfg, xi_full.shape[0]
        if c.gain == "zero":
            g = torch.zeros(B, self.E)
        elif c.gain == "one":
            g = torch.ones(B, self.E)
        elif c.gain == "const":
            g = torch.full((B, self.E), c.const)
        elif c.gain == "static":
            g = torch.sigmoid(self.theta).expand(B, self.E)
        elif c.gain == "mlp":
            x = xi_full[..., :6]
            if c.pad7:
                x = torch.cat([x, torch.zeros_like(x[..., :1])], -1)
            g = torch.sigmoid(self.gate(x))
        else:
            g = torch.sigmoid(r)
        if self.diag is not None and c.gain in ("mlp", "rec", "static"):
            self.diag.gate_sat += float(((g < 0.02) | (g > 0.98)).float().mean())
        return self.budget(g, c.budget) if c.budget is not None else g

    def init_state(self, B):
        return (torch.zeros(B, self.N), torch.zeros(B, self.E), torch.zeros(B, self.N), torch.zeros(B, self.E))

    def step(self, X, u, mask=None):
        z, S, m, r = X
        c = self.cfg
        M = self.W + S
        Bu = self.Bin(u)
        d = torch.tanh(Bu)
        zj = z[:, self.send]
        eps = d - self._rowsum(M * zj)
        xi = self.xi(z, m, M, r)
        G = self.gain(xi, r)
        a = self._rowsum(M * G * zj) + Bu + self.bz
        z_new = (1 - self.alpha) * z + self.alpha * torch.tanh(a)
        r_new = (1 - self.beta) * r + self.beta * self.gate(xi) if c.gain == "rec" else r
        if c.node_mod != "none":
            k = self.kappa
            if c.node_mod == "local":
                nb = self._rowsum(m[:, self.send]) / self.deg.clamp_min(1)
            else:
                nb = m.mean(1, keepdim=True).expand_as(m)
            m_new = (1 - self.gamma) * m + self.gamma * torch.tanh(k[0] * z + k[1] * eps ** 2 + k[2] * m + k[3] * nb + k[4])
            eta = torch.sigmoid(self.eta_ab[0] * m + self.eta_ab[1])        # eta_max = 1
        else:
            m_new = m
            eta = torch.full_like(m, 0.5)
        if c.s_off:
            S_new = S
        else:
            p = {"one": 1.0, "zero": 0.0, "fixed": torch.sigmoid(torch.tensor(4.0))}.get(c.perm)
            if c.perm == "learned":
                p = torch.sigmoid(xi @ self.pv + self.pc)
            norm = 1.0 + self._rowsum(zj * zj)
            inc = (eta * eps / norm)[:, self.recv] * p * zj
            if c.write_mask == "input":
                inc = inc * (u.abs().sum(-1, keepdim=True) > 0).to(inc.dtype)
            pre = c.lam * S + inc
            S_new = torch.clamp(pre, -2.0, 2.0)
            if self.diag is not None:
                self.diag.clip_hits += float((pre.abs() >= 2.0).float().mean())
        if self.diag is not None:
            self.diag.steps += 1
            self.diag.tanh_sat += float((torch.tanh(a).abs() >= 0.99).float().mean())
        new = (z_new, S_new, m_new, r_new)
        if mask is not None:                 # padding freezes every state
            mk = mask[:, None]
            new = tuple(mk * n + (1 - mk) * o for n, o in zip(new, X))
        return new, self.Dout(new[0])

    def forward(self, u, mask=None, return_states=False):
        """u (B,L,41), mask (B,L). Returns logits (B,L,16) (and the per-step state list)."""
        B, L, _ = u.shape
        X = self.init_state(B)
        outs, states = [], []
        for t in range(L):
            X, y = self.step(X, u[:, t], None if mask is None else mask[:, t])
            outs.append(y)
            if return_states:
                states.append(X)
        y = torch.stack(outs, 1)
        return (y, states) if return_states else y


def answer_loss(logits, y):
    """Cross-entropy averaged over all valid ANSWER positions."""
    keep = y >= 0
    return nn.functional.cross_entropy(logits[keep], y[keep])
