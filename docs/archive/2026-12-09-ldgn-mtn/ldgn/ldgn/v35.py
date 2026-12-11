"""LDGN 3.5 first prototype: differentiable typed-gate candidate.

Design-test artifact only. Uses decomposed complex state (policy-processable),
typed update equations, soft cleanup confidence, masks, and hard-forward
straight-through selection. Learning-procedure research: direct backprop is
the next test after escaping the invalid state-manifold problem that failed
2.1's soft clock/stack relaxations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ldgn.memory import Codebook
from ldgn.tasks import Episode, generate_tcc012_batch, generate_tcc4_primary
from ldgn.types import DEFAULT_D, EMPTY_VALUE, NUM_KEYS, NUM_VALUES, Token, TokenType


# ---------- differentiable typed-algebra primitives ----------
def pair_norm(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((x[..., 0] ** 2 + x[..., 1] ** 2).clamp_min(1e-20))


def geodesic_phase(s: torch.Tensor, v: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    dot = (s * v).sum(-1)
    cross = s[..., 0] * v[..., 1] - s[..., 1] * v[..., 0]
    delta = torch.atan2(cross, dot)
    ca, sa = torch.cos(g * delta), torch.sin(g * delta)
    return torch.stack([s[..., 0] * ca - s[..., 1] * sa,
                        s[..., 0] * sa + s[..., 1] * ca], dim=-1)


def cleanup_confidence(vec: torch.Tensor, codebook: Codebook, occupied: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vals = torch.from_numpy(codebook.values.astype(vec.dtype))  # [V,D,2]
    scores = (vec.unsqueeze(1) * vals.unsqueeze(0)).sum(dim=(-1, -2)) / codebook.D  # [B,V]
    top, arg = scores.max(dim=-1)
    vals_t = torch.from_numpy(codebook.values.astype(vec.dtype))
    # soft-decode: posterior over the codebook
    logits = scores / torch.finfo(vec.dtype).eps.clamp_min(0.1)
    post = torch.softmax(logits, dim=-1)
    conf = torch.where(occupied, top, -torch.ones_like(top))
    val_soft = (post.unsqueeze(-1) * vals_t.unsqueeze(0)).sum(dim=1)  # [B,D,2]
    return arg, conf, val_soft


class SoftMemory:
    def __init__(self, D: int = 32, device=None):
        self.keys = None
        self.D = D
        self.device = device

    def create(self, codebook: Codebook):
        self.codebook = codebook
        return self


class TypedMemoryBank(nn.Module):
    """Bindings + soft superposed bank + typed states."""

    def __init__(self, D: int = 32, S: int = 4, codebook: Optional[Codebook] = None) -> None:
        super().__init__()
        self.D = D
        self.S = S
        self.register_buffer("bank", torch.zeros(S, D, 2))
        self.register_buffer("occ", torch.zeros(S, NUM_KEYS))
        if codebook is not None:
            self.update_codebook(codebook)

    def update_codebook(self, cb: Codebook) -> None:
        self.register_buffer("values", torch.from_numpy(cb.values.astype(torch.float32)))
        self.register_buffer("keys", torch.from_numpy(cb.keys.astype(torch.float32)))

    def bind(self, key: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
        # unit-complex multiply
        return torch.stack([key[..., 0] * val[..., 0] - key[..., 1] * val[..., 1],
                            key[..., 0] * val[..., 1] + key[..., 1] * val[..., 0]], dim=-1)

    def write(self, key_id: torch.Tensor, value_id: torch.Tensor, amount: torch.Tensor, slot: int = 0) -> None:
        if not hasattr(self, "keys"):
            raise RuntimeError("codebook not attached")
        k = self.keys[key_id]
        v = self.values[value_id]
        b = self.bind(k, v)
        self.bank[slot] = self.bank[slot] + amount.view(-1, 1, 1) * b

    def read(self, key_id: torch.Tensor, slot: int = 0):
        if not hasattr(self, "keys"):
            raise RuntimeError("codebook not attached")
        k = self.keys[key_id]
        conj = torch.stack([k[..., 0], -k[..., 1]], dim=-1)
        # unbind = conj(k) * bank
        m = self.bank[slot].unsqueeze(0) if self.bank.dim() == 2 else self.bank[slot]
        # m: [B,D,2] if batched bank entries
        if self.bank[slot].dim() == 2:
            m = self.bank[slot].unsqueeze(0)
        out = self.bind(conj, m[0] if m.dim() == 3 else m)
        occ = self.occ[slot, key_id]
        scores = (out.unsqueeze(1) * self.values.unsqueeze(0)).sum(dim=(-1, -2)) / self.D
        return out, scores, occ


class TypedGate(nn.Module):
    """Compact per-token typed operator gate (arm D candidate).

    Alpha positive coefficients >=0; not claims about the algorithm's exact
    invariant.
    """

    def __init__(self, token_types: int = 5, hidden: int = 32, mem_dim: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(token_types, hidden)
        # scalar features: key/val present, timer, phase residue approx, memory norm
        self.mlp = nn.Sequential(
            nn.Linear(hidden + 5, hidden), nn.Tanh(),
            nn.Linear(hidden, 2, bias=True),
        )
        self.phase = nn.Parameter(torch.zeros(1))
        self.mem_dim = mem_dim

    def forward(self, tt: torch.Tensor, feats: torch.Tensor):
        x = torch.cat([self.emb(tt), feats], dim=-1)
        gate_logits = self.mlp(x)
        gate = torch.sigmoid(gate_logits[:, 0])
        # exposure to phase: only rotate if learned gate indicates event-type
        rotate_amt = torch.sigmoid(gate_logits[:, 1])
        return gate, rotate_amt


# ---------- route through the same v2.1 machine (alias compatibility) ----------
def one_hot(num: int, x: torch.Tensor) -> torch.Tensor:
    return F.one_hot(x, num_classes=num).float()
