"""Standard sequence baselines for LDGN-Bench v1: GRU / LSTM / Transformer.

Shared interface: SequenceClassifier(vocab, num_classes, ...) with
train_model(model, task split fns, budget) and evaluate(). Matched regimes:
iso-data (same examples/updates) always; iso-param via param_count targeting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn


class GRUClassifier(nn.Module):
    def __init__(self, vocab: int, num_classes: int, emb: int = 16, hidden: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.gru = nn.GRU(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(self.emb(x))
        return self.out(h.squeeze(0))


class LSTMClassifier(nn.Module):
    def __init__(self, vocab: int, num_classes: int, emb: int = 16, hidden: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(self.emb(x))
        return self.out(h.squeeze(0))


class TransformerClassifier(nn.Module):
    def __init__(self, vocab: int, num_classes: int, d_model: int = 64, nhead: int = 4,
                 layers: int = 2, max_len: int = 2048, ff_mult: int = 4) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=ff_mult * d_model,
                                           batch_first=True)
        self.ff_mult = ff_mult
        self.enc = nn.TransformerEncoder(layer, num_layers=layers)
        self.out = nn.Linear(d_model, num_classes)
        self.max_len = max_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        assert L <= self.max_len, f"length {L} exceeds max_len {self.max_len}"
        h = self.emb(x) + self.pos(torch.arange(L, device=x.device)).unsqueeze(0)
        h = self.enc(h)
        return self.out(h[:, -1])


def ssm_scan_loop(a: torch.Tensor, bu: torch.Tensor) -> torch.Tensor:
    """Reference diagonal scan: h_t = a_t*h_{t-1} + bu_t. a, bu: [B,L,H]."""
    B, L, _ = a.shape
    h = torch.zeros(B, a.shape[-1], device=a.device, dtype=a.dtype)
    outs = []
    for t in range(L):
        h = a[:, t] * h + bu[:, t]
        outs.append(h.unsqueeze(1))
    return torch.cat(outs, dim=1)


def ssm_scan_fast(a: torch.Tensor, bu: torch.Tensor) -> torch.Tensor:
    """Hillis-Steele parallel scan: division-free, hence stable under saturation.

    Represents each step as a pair (m, v) with associative combine
    (m1,v1)+(m2,v2) = (m1*m2, m1*v2+v1). log2(ceil(L)) vectorized rounds give
    exactly h_t = a_t*h_{t-1} + bu_t using only multiplies/adds — no division,
    so saturated gates (a~0) cannot blow up. Matches the loop to float
    tolerance (equivalence-tested in test_bench.py, incl. adversarial gates).
    """
    B, L, H = a.shape
    n = 1
    while n < L:
        n *= 2
    if n > L:
        pad = n - L
        a = torch.cat([a, torch.ones(B, pad, H, device=a.device, dtype=a.dtype)], dim=1)
        bu = torch.cat([bu, torch.zeros(B, pad, H, device=bu.device, dtype=bu.dtype)], dim=1)
    m, v = a, bu
    d = 1
    while d < n:
        # identity pairs (m=1, v=0) for out-of-range: BOTH halves initialized
        m_shift = torch.ones_like(m)
        v_shift = torch.zeros_like(v)
        m_shift[:, d:] = m[:, :-d]
        v_shift[:, d:] = v[:, :-d]
        # combine(earlier=(m_shift,v_shift), later=(m,v)): v_new = m_later*v_earlier + v_later
        v = m * v_shift + v
        m = m_shift * m
        d *= 2
    return v[:, :L]


class SelectiveSSMClassifier(nn.Module):
    """Simplified selective state-space classifier (pure-torch Mamba-class baseline).

    Diagonal selective scan: h_t = a_t * h_{t-1} + B_t x_t, y_t = C_t . h_t,
    with input-dependent decay a_t = exp(-softplus(A_t)) in (0, 1). Covers the
    selective-SSM architecture class on CPU; NOT the official CUDA kernels.
    Forward uses the closed-form parallel scan (equivalence-tested vs the loop).
    """

    def __init__(self, vocab: int, num_classes: int, emb: int = 16, hidden: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.in_proj = nn.Linear(emb, 2 * hidden)
        self.A_log = nn.Parameter(torch.zeros(hidden))
        self.B_proj = nn.Linear(emb, hidden)
        self.C_proj = nn.Linear(emb, hidden)
        self.u_proj = nn.Linear(emb, hidden)
        self.out = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x)  # [B, L, E]
        gate = self.in_proj(e)  # [B, L, 2H]
        a = torch.exp(-torch.nn.functional.softplus(gate[..., : gate.shape[-1] // 2] + self.A_log))
        B = self.B_proj(e)
        C = torch.sigmoid(self.C_proj(e))
        u = self.u_proj(e)
        h_seq = ssm_scan_fast(a, B * u)
        return self.out((C * h_seq)[:, -1])


class GatedLinearAttentionClassifier(nn.Module):
    """Simplified gated linear-attention classifier (pure-torch DeltaNet-class baseline).

    Fast weight: S_t = g_t * S_{t-1} + v_t k_t^T; readout y_t = S_t q_t / (1 + |S_t q_t|).
    Covers the linear-attention architecture class on CPU; NOT official kernels.
    """

    def __init__(self, vocab: int, num_classes: int, emb: int = 16, hidden: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.qkv = nn.Linear(emb, 3 * hidden)
        self.gate = nn.Linear(emb, 1)
        self.out = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x)
        q, k, v = self.qkv(e).chunk(3, dim=-1)
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        g = torch.sigmoid(self.gate(e)).squeeze(-1)  # [B, L]
        B, L, H = q.shape
        S = torch.zeros(B, H, H, device=x.device, dtype=e.dtype)
        outs = []
        for t in range(L):
            S = g[:, t].view(B, 1, 1) * S + v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(-2)
            y = (S @ q[:, t].unsqueeze(-1)).squeeze(-1)
            outs.append(y.unsqueeze(1) / (1.0 + y.norm(dim=-1, keepdim=True).unsqueeze(1)))
        return self.out(torch.cat(outs, dim=1)[:, -1])


BASELINES = {"gru": GRUClassifier, "lstm": LSTMClassifier, "transformer": TransformerClassifier,
             "ssm": SelectiveSSMClassifier, "gla": GatedLinearAttentionClassifier}


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass
class Budget:
    updates: int = 2000
    batch_size: int = 32
    lr: float = 0.003
    weight_decay: float = 0.01
    grad_clip: float = 1.0


def train_classifier(model: nn.Module, gen: Callable[[int, int, int], Tuple[np.ndarray, np.ndarray]],
                     seed: int, budget: Budget, train_lengths: List[int]) -> Tuple[nn.Module, List[float]]:
    """Train on generated batches; gen(length, batch, seed) -> (x, y)."""
    # pinned single thread: pooled workers must not fight over OpenBLAS threads
    from ldgn.bench.env import configure_threads
    configure_threads()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1_000_000)
    opt = torch.optim.AdamW(model.parameters(), lr=budget.lr, weight_decay=budget.weight_decay)
    losses: List[float] = []
    step_rng = np.random.default_rng(seed + 2_000_000)
    for upd in range(budget.updates):
        L = int(step_rng.choice(train_lengths))
        xb, yb = gen(L, budget.batch_size, int(rng.integers(0, 2 ** 31)))
        xt = torch.from_numpy(xb); yt = torch.from_numpy(yb)
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(xt), yt)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), budget.grad_clip)
        opt.step()
        losses.append(float(loss.item()))
    return model, losses


@torch.no_grad()
def evaluate_classifier(model: nn.Module, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    preds = []
    for s in range(0, x.shape[0], 64):
        preds.append(model(torch.from_numpy(x[s:s + 64])).argmax(dim=-1))
    preds = torch.cat(preds, dim=0).numpy()
    return {"accuracy": float((preds == y).mean()), "count": len(y)}


def iso_param_config(vocab: int, num_classes: int, kind: str, target: int, max_len: int = 2048) -> Dict[str, int]:
    """Search width so trainable params land within 5% of target (iso-parameter regime)."""
    best = None
    if kind == "transformer":
        for d_model, nhead, layers, ff in [(16, 2, 1, 2), (16, 2, 1, 4), (16, 2, 2, 2), (24, 2, 1, 2),
                                           (32, 2, 1, 2), (32, 2, 1, 4), (32, 2, 2, 2), (64, 2, 1, 2),
                                           (64, 2, 1, 4), (64, 4, 1, 4), (64, 4, 2, 4), (96, 4, 2, 4),
                                           (128, 4, 2, 4), (128, 8, 2, 4), (128, 8, 3, 4)]:
            m = TransformerClassifier(vocab, num_classes, d_model=d_model, nhead=nhead, layers=layers,
                                       ff_mult=ff, max_len=max_len)
            d = abs(param_count(m) - target)
            if best is None or d < best[0]:
                best = (d, {"d_model": d_model, "nhead": nhead, "layers": layers, "ff_mult": ff,
                            "max_len": max_len})
        assert best is not None
        cfg = best[1]
        return {**cfg, "params": param_count(TransformerClassifier(vocab, num_classes, **cfg))}
    for h in range(8, 513, 4):
        m = BASELINES[kind](vocab, num_classes, hidden=h)
        d = abs(param_count(m) - target)
        if best is None or d < best[0]:
            best = (d, h)
    assert best is not None
    return {"hidden": best[1], "params": param_count(BASELINES[kind](vocab, num_classes, hidden=best[1]))}


def iso_param_hidden(vocab: int, num_classes: int, kind: str, target: int, emb: int = 16) -> Dict[str, int]:
    """Search hidden width so trainable params land within 5% of target."""
    return iso_param_config(vocab, num_classes, kind, target)
