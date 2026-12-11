"""GRU baseline for LDGN 2.1: same external tokens and final labels, final CE over 17 classes.

Token encoding: each Token is featurized as concatenated embeddings of its
discrete fields (type, key, value, trigger_key, trigger_value, dest_key,
delay, period, residue); absent fields use dedicated NONE indices. A GRU
reads the episode; a linear readout on the final hidden state predicts the
17 answer classes. Supervision-matched comparison is against the E1c
answer-only policy; comparison against the trace policy is explicitly
privileged (traces vs final labels only).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn

from ldgn.tasks import Episode, generate_tcc4_primary
from ldgn.types import EMPTY_VALUE, NUM_KEYS, NUM_VALUES

N_CLASSES = NUM_VALUES + 1  # 0..15 + EMPTY(16)

# Field cardinalities including NONE=0 offset slot
FIELD_SIZES = {
    "type": 5,      # CONFIG, WRITE, ARM, EVENT, QUERY
    "key": 5,       # none + 0..3
    "value": 17,    # none + 0..15
    "trig_key": 5,
    "trig_val": 17,
    "dest": 5,
    "delay": 5,     # none + 1..4
    "period": 4,    # none + 8/13/19
    "residue": 20,  # none + 0..18
}
PERIOD_TO_IDX = {8: 1, 13: 2, 19: 3}


def encode_token_ids(ep: Episode) -> np.ndarray:
    """Encode episode tokens to [L, 9] integer field IDs (0 = absent)."""
    from ldgn.types import TokenType

    rows = []
    for tok in ep.tokens:
        rows.append([
            list(TokenType).index(tok.token_type),
            0 if tok.key is None else tok.key + 1,
            0 if tok.value is None else tok.value + 1,
            0 if tok.trigger_key is None else tok.trigger_key + 1,
            0 if tok.trigger_value is None else tok.trigger_value + 1,
            0 if tok.dest_key is None else tok.dest_key + 1,
            0 if tok.delay is None else tok.delay,
            0 if tok.period is None else PERIOD_TO_IDX[tok.period],
            0 if tok.residue is None else tok.residue + 1,
        ])
    return np.asarray(rows, dtype=np.int64)


class GRUEpisodeClassifier(nn.Module):
    """Embedding-concat GRU with final-state 17-class readout."""

    def __init__(self, emb_dim: int = 8, hidden_dim: int = 64) -> None:
        super().__init__()
        self.embs = nn.ModuleList(
            [nn.Embedding(n, emb_dim) for n in FIELD_SIZES.values()]
        )
        self.gru = nn.GRU(len(FIELD_SIZES) * emb_dim, hidden_dim, batch_first=True)
        self.readout = nn.Linear(hidden_dim, N_CLASSES)
        self.hidden_dim = hidden_dim

    def forward(self, field_ids: torch.Tensor) -> torch.Tensor:
        parts = [emb(field_ids[..., i]) for i, emb in enumerate(self.embs)]
        x = torch.cat(parts, dim=-1)
        _, h = self.gru(x)
        return self.readout(h.squeeze(0))


@dataclass
class GRUConfig:
    seed: int = 1
    updates: int = 2000
    batch_size: int = 32
    lr: float = 0.003
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    hidden_dim: int = 64
    emb_dim: int = 8


def _batch_episodes(length: int, batch_size: int, seed: int) -> List[Episode]:
    eps, _ = generate_tcc4_primary(length=length, num_episodes=batch_size, seed=seed)
    return eps


def _collate(eps: List[Episode]) -> Tuple[torch.Tensor, torch.Tensor]:
    max_l = max(len(ep.tokens) for ep in eps)
    ids = np.zeros((len(eps), max_l, len(FIELD_SIZES)), dtype=np.int64)
    mask = np.zeros((len(eps), max_l), dtype=np.float32)
    for i, ep in enumerate(eps):
        arr = encode_token_ids(ep)
        ids[i, : arr.shape[0]] = arr
        mask[i, : arr.shape[0]] = 1.0
    targets = torch.tensor([ep.target for ep in eps], dtype=torch.long)
    return torch.from_numpy(ids), targets


def train_gru(cfg: GRUConfig) -> Tuple[GRUEpisodeClassifier, List[float]]:
    """Train GRU classifier with the same budget/curriculum family as trace policies."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = GRUEpisodeClassifier(emb_dim=cfg.emb_dim, hidden_dim=cfg.hidden_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    losses: List[float] = []
    for upd in range(1, cfg.updates + 1):
        frac = upd / max(1, cfg.updates)
        if frac < 0.20:
            L = int(rng.choice([8, 16]))
        elif frac < 0.50:
            L = int(rng.choice([8, 16, 32]))
        else:
            L = int(rng.choice([8, 16, 32, 64]))
        eps = _batch_episodes(L, cfg.batch_size, int(cfg.seed * 1_000_000 + upd))
        ids, targets = _collate(eps)
        opt.zero_grad()
        logits = model(ids)
        loss = nn.functional.cross_entropy(logits, targets)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        losses.append(float(loss.item()))
    return model, losses


@torch.no_grad()
def evaluate_gru(model: GRUEpisodeClassifier, eps: List[Episode]) -> dict:
    """Balanced/ordinary accuracy of the GRU on episodes (final-answer only)."""
    ids, targets = _collate(eps)
    preds = model(ids).argmax(dim=-1)
    e_tot = sum(1 for ep in eps if ep.target == EMPTY_VALUE)
    e_ok = sum(1 for ep, p in zip(eps, preds.tolist()) if ep.target == EMPTY_VALUE and p == EMPTY_VALUE)
    n_tot = len(eps) - e_tot
    n_ok = sum(1 for ep, p in zip(eps, preds.tolist()) if ep.target != EMPTY_VALUE and p == ep.target)
    bal = 0.5 * ((e_ok / max(1, e_tot)) + (n_ok / max(1, n_tot)))
    return {"bal": bal, "ord": float((preds == targets).float().mean()),
            "empty_rec": e_ok / max(1, e_tot), "nonempty": n_ok / max(1, n_tot)}
