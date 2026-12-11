"""Consumer-agnostic interface to the rev15 fabric (uca-tests/unified-computational-architecture-rev15.md, §17).

The testbed is not tailored to any consumer. A downstream system uses the fabric only through this module:

    cfg = FabricConfig(vocab=22, out=8, units=35)          # every field has the rev15 default
    core = FabricCore(cfg)                                  # an nn.Module
    state = core.init_state(batch)                          # FabricState: z, rho, frame, q
    state = core.step(state, tokens)                        # one input step (§5.1), tokens: LongTensor[B]
    feats = core.features(state, last_tokens)               # readout features (§5.5), Tensor[B, F]
    logits = core.head(feats)                               # task head; consumers may attach their own
    save(core, "ckpt.pt"); core2 = load("ckpt.pt")          # config + weights + code version, one file

Guarantees (§17.2): the step semantics equal Fabric15.rollout token by token; state is a plain dataclass
of tensors (no hidden module state); the checkpoint records CONTRACT_VERSION and refuses a mismatch.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import torch
from torch import nn

from .fabric15 import Fabric15, cmul, so4_act_q

CONTRACT_VERSION = "16.0"


@dataclass
class FabricConfig:
    vocab: int
    out: int
    units: int = 35
    dt: float = 0.1
    substeps: int = 2
    c_scale: float = 0.2
    bind: str = "register"        # register | prev | bilinear | none
    gate_bias: float = 4.0        # context-register gate bias b_a
    query: str = "register"       # register | last
    gate: str = "state"           # state (G1, default) | token (G0) | rel (G2)
    q_bias: float = -1.0
    eps_q: float = 0.1
    couple: str = "dense"         # dense | none
    rho_min: float = 0.1
    act: str = "u1"               # operator action on the query register: u1 (default) | so4 | none (rev16 §4.5)
    extra: dict = field(default_factory=dict)


@dataclass
class FabricState:
    re: torch.Tensor
    im: torch.Tensor
    rho_re: torch.Tensor
    rho_im: torch.Tensor
    f_re: torch.Tensor
    f_im: torch.Tensor
    q_re: torch.Tensor
    q_im: torch.Tensor
    prev: torch.Tensor | None = None   # previous token (LongTensor[B]) or None at t = 0

    def detach(self) -> "FabricState":
        return FabricState(**{k: (v.detach() if torch.is_tensor(v) else v) for k, v in dataclasses.asdict(self).items()})


class FabricCore(nn.Module):
    def __init__(self, cfg: FabricConfig):
        super().__init__()
        self.cfg = cfg
        kw = {k: v for k, v in dataclasses.asdict(cfg).items() if k not in ("vocab", "out", "units", "extra")}
        kw["act"] = {"u1": True, "so4": "so4q", "none": False}[cfg.act]
        self.net = Fabric15(cfg.vocab, cfg.out, cfg.units, **kw, **cfg.extra)

    @property
    def head(self) -> nn.Linear:
        return self.net.out

    def init_state(self, batch: int) -> FabricState:
        N = self.cfg.units
        z, one = torch.zeros(batch, N), torch.ones(batch, N)
        return FabricState(z, z.clone(), one, z.clone(), one.clone(), z.clone(), z.clone(), z.clone(), None)

    def step(self, s: FabricState, x: torch.Tensor) -> FabricState:
        n = self.net
        bre, bim = n.B_re[x], n.B_im[x]
        rre, rim, fre, fim = s.rho_re, s.rho_im, s.f_re, s.f_im
        if s.prev is not None and n.bind in ("register", "prev"):
            pa = n.phi[s.prev]
            ere, eim = torch.cos(pa), torch.sin(pa)
            if n.bind == "prev":
                fre, fim = ere, eim
            else:
                feat = torch.cat([n.B_re[s.prev], n.B_im[s.prev], bre, bim], -1)
                a = torch.sigmoid(feat @ n.u_a + n.b_a).unsqueeze(-1)
                rre, rim = (1 - a) * rre + a * ere, (1 - a) * rim + a * eim
                mod = torch.sqrt(rre * rre + rim * rim)
                ok = mod >= n.rho_min
                safe = mod.clamp(min=1e-8)
                fre, fim = torch.where(ok, rre / safe, fre), torch.where(ok, rim / safe, fim)
            ure, uim = cmul(bre, bim, fre, fim)
        elif s.prev is not None and n.bind == "bilinear":
            ure, uim = cmul(bre, bim, n.W_re[s.prev], n.W_im[s.prev])
        else:
            ure, uim = bre, bim
        qre, qim = s.q_re, s.q_im
        if n.query == "register":
            c = n.gate_value(bre, bim, qre, qim, s.re, s.im).unsqueeze(-1)
            pq = n.phi[x]
            if n.act == "so4q":
                qre, qim = so4_act_q(qre, qim, n.psi[x])
            elif n.act:
                ps = n.psi[x]
                qre, qim = cmul(qre, qim, torch.cos(ps), torch.sin(ps))
            qre, qim = (1 - c) * qre + c * torch.cos(pq), (1 - c) * qim + c * torch.sin(pq)
        re, im = s.re, s.im
        beta = nn.functional.softplus(n.beta_raw)
        if n.dynamics == "sum":
            re, im = re + ure, im + uim
        else:
            for _ in range(n.K):
                re, im = n.substep(re, im, ure, uim, beta, n.C_re, n.C_im)
        return FabricState(re, im, rre, rim, fre, fim, qre, qim, x)

    def features(self, s: FabricState, last: torch.Tensor) -> torch.Tensor:
        self.net.q_frame = (s.q_re, s.q_im)
        return self.net.features(last.view(-1, 1), s.re, s.im)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.init_state(x.shape[0])
        for t in range(x.shape[1]):
            s = self.step(s, x[:, t])
        return self.head(self.features(s, x[:, -1]))


def save(core: FabricCore, path) -> None:
    torch.save({"contract": CONTRACT_VERSION, "config": dataclasses.asdict(core.cfg), "state_dict": core.state_dict()}, path)


def load(path) -> FabricCore:
    blob = torch.load(path, weights_only=False)
    if blob.get("contract") != CONTRACT_VERSION:
        raise ValueError(f"checkpoint contract {blob.get('contract')} != {CONTRACT_VERSION}")
    core = FabricCore(FabricConfig(**blob["config"]))
    core.load_state_dict(blob["state_dict"])
    return core
