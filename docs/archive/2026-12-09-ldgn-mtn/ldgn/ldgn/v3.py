"""LDGN 3.0 prototype: macro-instructions + search-distill answer-only learning.

Design (from v2.1 findings):
- The v2.1 controller makes ~5-8 micro-decisions per token (~1000/episode);
  answer-only REINFORCE cannot explore that space. Macros collapse each token
  to ONE learned decision; the executor still decomposes macros into the
  verified v2.1 micro-instructions transactionally.
- Answer-only training = beam search over macro actions scored ONLY by the
  final emitted answer (plus validity/cost), then distillation of successful
  trajectories into the policy (self-imitation / DAgger-style rounds).
  No oracle instruction labels are used anywhere in v3 training.
- Controller: token-type embedding + state features through a shared MLP with
  per-token-type macro masks (factored heads by construction of the mask).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn

from ldgn.catalog import LABEL_TO_ID, valid_mask
from ldgn.executor import begin_token, create_context, step
from ldgn.memory import Codebook
from ldgn.orchestrator import FEATURE_WIDTH, extract_features
from ldgn.tasks import Episode, generate_tcc012_batch, generate_tcc4_primary
from ldgn.traces import (ID_CLEANUP, ID_CMP_RES_0, ID_CMP_RES_X, ID_CMP_TIMER_0,
                         ID_CMP_TRIG, ID_EMIT_VAL, ID_LOAD_CONFIG, ID_NOOP,
                         ID_OVERWRITE_DEST, ID_OVERWRITE_X, ID_PROJECT, ID_ROTATE,
                         ID_SELECT, ID_SET_TIMER, ID_STOP, ID_TICK, ID_CLEAR_TIMER,
                         ID_UNBIND_TRIG, ID_UNBIND_X)
from ldgn.types import DEFAULT_D, EMPTY_VALUE, TOKEN_TYPE_TO_ID, TokenType

ID_EMIT_EMPTY = LABEL_TO_ID["EMIT(CONST_EMPTY)->OUT"]

MACROS = (
    "LOAD_CONFIG", "SKIP", "OVERWRITE", "IGNORE", "ROTATE", "TICK_SEQ", "NOOP",
    "ARM_GUARD", "QUERY_COND", "QUERY_DIRECT", "EMIT_EMPTY",
)
MACRO_ID = {m: i for i, m in enumerate(MACROS)}
MACRO_BY_TOKEN = {
    TokenType.CONFIG: ("LOAD_CONFIG", "SKIP"),
    TokenType.WRITE: ("OVERWRITE", "IGNORE"),
    TokenType.EVENT: ("ROTATE", "TICK_SEQ", "NOOP"),
    TokenType.ARM: ("ARM_GUARD", "NOOP"),
    TokenType.QUERY: ("QUERY_COND", "QUERY_DIRECT", "EMIT_EMPTY"),
}


def macro_mask(token_type: TokenType, w=None) -> np.ndarray:
    """Legal macros by token type AND execution-context semantics.

    Token type is necessary but not sufficient:
    - QUERY_COND requires a query residue;
    - ROTATE is the non-timer event advance; a timer task must tick.
    - ARM_GUARD is only meaningful for a timer task.
    - DIRECT retrieval is the identity query for timer tasks.
    This mirrors structural-validity masks in v2.1: every operation's legality
    comes from typed state, not learned guessing.
    """
    if token_type == TokenType.EVENT:
        timer_task = w is not None and w.R.delay is not None and w.R.trig_key is not None
        names = ("TICK_SEQ", "NOOP") if timer_task else ("ROTATE", "NOOP")
    elif token_type == TokenType.ARM:
        timer_task = w is not None and w.R.delay is not None and w.R.trig_key is not None
        names = ("ARM_GUARD", "NOOP") if timer_task else ("NOOP",)
    elif token_type == TokenType.QUERY:
        names = ("QUERY_COND", "EMIT_EMPTY") if w is not None and w.x.residue is not None \
            else ("QUERY_DIRECT", "EMIT_EMPTY")
    else:
        names = MACRO_BY_TOKEN[token_type]
    m = np.zeros(len(MACROS), dtype=bool)
    for name in names:
        m[MACRO_ID[name]] = True
    return m


def run_macro(w, macro: str, codebook: Codebook) -> None:
    """Execute one macro atomically-ish via verified v2.1 micro-instructions."""
    tt = w.x.token_type

    def ex(act: int) -> None:
        step(w, act, codebook)

    if macro == "LOAD_CONFIG":
        ex(ID_LOAD_CONFIG); ex(ID_STOP)
    elif macro in ("SKIP", "IGNORE", "NOOP"):
        ex(ID_STOP)
    elif macro == "OVERWRITE":
        ex(ID_OVERWRITE_X); ex(ID_STOP)
    elif macro == "ROTATE":
        ex(ID_ROTATE); ex(ID_STOP)
    elif macro == "TICK_SEQ":
        ex(ID_TICK); ex(ID_CMP_TIMER_0)
        if w.R.timer_active and w.T.flag:
            ex(ID_OVERWRITE_DEST); ex(ID_CLEAR_TIMER)
        ex(ID_STOP)
    elif macro == "ARM_GUARD":
        # Exact-math binding/cleanup defines legality internally; the orchestrator
        # selects this whole conditional operation rather than every micro-step.
        ex(ID_UNBIND_TRIG); ex(ID_CLEANUP); ex(ID_CMP_TRIG)
        if (not w.R.timer_active) and w.T.flag:
            ex(ID_SET_TIMER)
        ex(ID_STOP)
    elif macro == "QUERY_COND":
        ex(ID_PROJECT)
        ex(ID_CMP_RES_0 if w.x.residue is None else ID_CMP_RES_X)
        ex(ID_UNBIND_X); ex(ID_CLEANUP); ex(ID_SELECT); ex(ID_EMIT_VAL)
    elif macro == "QUERY_DIRECT":
        ex(ID_UNBIND_X); ex(ID_CLEANUP); ex(ID_EMIT_VAL)
    elif macro == "EMIT_EMPTY":
        ex(ID_EMIT_EMPTY)
    else:
        raise ValueError(macro)


def clone_context(w):
    return copy.deepcopy(w)


def state_signature(w) -> tuple:
    return (
        w.failure_reason, w.emitted_value, w.R.trig_key, w.R.trig_val, w.R.dest_key,
        w.R.delay, w.R.period, w.R.timer_active, w.R.timer_remaining, w.Q.advances,
        tuple(int(x) for x in w.M.ledger.flatten()), tuple(bool(x) for x in w.M.occupancy.flatten()),
    )


class MacroPolicy(nn.Module):
    """Factored macro controller: token embedding + state MLP, macro-masked heads."""

    def __init__(self, hidden: int = 128, emb_dim: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(len(TOKEN_TYPE_TO_ID), emb_dim)
        self.net = nn.Sequential(
            nn.Linear(FEATURE_WIDTH + emb_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, len(MACROS)),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, tt_ids: torch.Tensor, feats: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.emb(tt_ids), feats], dim=-1)
        logits = self.net(x)
        logits = logits.masked_fill(~masks, float("-inf"))
        return torch.log_softmax(logits, dim=-1)

    @torch.no_grad()
    def greedy(self, w) -> str:
        tt = torch.tensor([TOKEN_TYPE_TO_ID[w.x.token_type]], dtype=torch.long)
        ft = torch.from_numpy(extract_features(w, "state_conditioned")).unsqueeze(0)
        mk = torch.from_numpy(macro_mask(w.x.token_type, w)).unsqueeze(0)
        return MACROS[int(torch.argmax(self.forward(tt, ft, mk)[0]).item())]

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


@dataclass
class BeamItem:
    score: float
    w: object
    samples: list = field(default_factory=list)  # (tt_id, feature, mask, macro_id)


def beam_search_episode(policy: Optional[MacroPolicy], ep: Episode, codebook: Codebook,
                        beam_width: int = 48, prior_weight: float = 1.0) -> Optional[List]:
    """Find a macro trajectory whose final emission equals ep.target.

    Scoring uses ONLY final-answer success (checked at the end), validity
    (failures pruned), a small per-token cost, and optionally the current
    policy prior. No oracle actions or intermediate labels are consulted.
    Contexts are immutable across branches (begin_token on fresh clones).
    """
    beam = [BeamItem(0.0, create_context(D=DEFAULT_D))]
    for idx, tok in enumerate(ep.tokens):
        cand: Dict[tuple, BeamItem] = {}
        for item in beam:
            if item.w.failure_reason is not None:
                continue
            base = clone_context(item.w)
            begin_token(base, tok, idx)
            tt_id = TOKEN_TYPE_TO_ID[tok.token_type]
            feat = extract_features(base, "state_conditioned")
            mask = macro_mask(tok.token_type, base)
            if policy is not None:
                with torch.no_grad():
                    lp = policy(torch.tensor([tt_id]), torch.from_numpy(feat).unsqueeze(0),
                                torch.from_numpy(mask).unsqueeze(0))[0].numpy()
            else:
                lp = np.full(len(MACROS), -np.log(max(1, int(mask.sum()))), dtype=np.float32)
                lp[~mask] = -1e9
            for mi in np.flatnonzero(mask):
                w2 = clone_context(base)
                run_macro(w2, MACROS[int(mi)], codebook)
                if w2.failure_reason is not None:
                    continue
                sc = item.score + prior_weight * float(lp[int(mi)]) - 0.001
                sig = state_signature(w2)
                sample = (tt_id, feat, mask, int(mi))
                old = cand.get(sig)
                if old is None or sc > old.score:
                    cand[sig] = BeamItem(sc, w2, item.samples + [sample])
        if not cand:
            return None
        beam = sorted(cand.values(), key=lambda b: b.score, reverse=True)[:beam_width]
    winners = [b for b in beam if b.w.emitted_value == ep.target]
    if not winners:
        return None
    return max(winners, key=lambda b: b.score).samples


def run_greedy_episode(policy: MacroPolicy, ep: Episode, codebook: Codebook) -> Optional[int]:
    w = create_context(D=DEFAULT_D)
    for idx, tok in enumerate(ep.tokens):
        begin_token(w, tok, idx)
        run_macro(w, policy.greedy(w), codebook)
        if w.failure_reason is not None:
            return None
    return w.emitted_value


def evaluate_macro(policy: MacroPolicy, episodes: Sequence[Episode], codebook: Codebook) -> Dict[str, float]:
    empty_tot = empty_ok = non_tot = non_ok = 0
    for ep in episodes:
        pred = run_greedy_episode(policy, ep, codebook)
        ok = pred == ep.target
        if ep.target == EMPTY_VALUE:
            empty_tot += 1; empty_ok += int(ok)
        else:
            non_tot += 1; non_ok += int(ok)
    bal = 0.5 * ((empty_ok / max(1, empty_tot)) + (non_ok / max(1, non_tot))) \
        if (empty_tot and non_tot) else (empty_ok + non_ok) / max(1, empty_tot + non_tot)
    return {"balanced_accuracy": float(bal), "num_episodes": float(len(episodes))}


@dataclass
class SDConfig:
    task: str = "TCC-4"  # TCC-4 | TCC-2 | recall-mqar | recall-rep | recall-del
    seed: int = 1
    rounds: int = 6
    episodes_per_round: int = 128
    beam_width: int = 48
    epochs: int = 3
    lr: float = 3e-3
    D: int = DEFAULT_D
    hidden: int = 128


def _episodes_for(task: str, L: int, n: int, seed: int) -> List[Episode]:
    if task == "TCC-4":
        return generate_tcc4_primary(length=L, num_episodes=n, seed=seed)[0]
    if task in ("TCC-1", "TCC-2"):
        return generate_tcc012_batch(task, length=L, num_episodes=n, seed=seed)[0]
    from ldgn.bench.tcc_convert import build_recall_episodes
    mode, n_pairs, kw = {"recall-mqar": ("mqar", 8, {"n_keys": 4}),
                         "recall-rep": ("repeated_key", 16, {}),
                         "recall-del": ("delayed_recall", 8, {"delay": 64})}[task]
    return build_recall_episodes(n_pairs, n, seed, mode=mode, **kw)


def train_search_distill(cfg: SDConfig):
    """Iterative beam-search distillation (answer-only). Returns (policy, codebook, history)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    codebook = Codebook.create(D=cfg.D, seed=42)
    policy = MacroPolicy(hidden=cfg.hidden)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=0.01)
    dataset: List[Tuple[int, np.ndarray, np.ndarray, int]] = []
    history: List[Dict[str, float]] = []
    for rnd in range(cfg.rounds):
        L = int(rng.choice([8, 16] if rnd < 2 else [16, 32] if rnd < 4 else [32, 64]))
        eps = _episodes_for(cfg.task, L, cfg.episodes_per_round, int(cfg.seed * 100000 + rnd))
        found = 0
        for ep in eps:
            s = beam_search_episode(policy if rnd > 0 else None, ep, codebook, cfg.beam_width)
            if s is not None:
                found += 1; dataset.extend(s)
        losses = []
        if dataset:
            tt = torch.tensor([d[0] for d in dataset], dtype=torch.long)
            ft = torch.from_numpy(np.stack([d[1] for d in dataset]))
            mk = torch.from_numpy(np.stack([d[2] for d in dataset]))
            ac = torch.tensor([d[3] for d in dataset], dtype=torch.long)
            for _ in range(cfg.epochs):
                perm = torch.randperm(len(dataset))
                for s0 in range(0, len(dataset), 512):
                    b = perm[s0:s0 + 512]
                    opt.zero_grad()
                    lp = policy(tt[b], ft[b], mk[b])
                    loss = -lp.gather(1, ac[b].unsqueeze(1)).squeeze(1).mean()
                    loss.backward(); torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
                    losses.append(float(loss.item()))
        eval_eps = _episodes_for(cfg.task, 64, 128, 777000 + rnd)
        ev = evaluate_macro(policy, eval_eps, codebook)
        history.append({"round": float(rnd), "length": float(L),
                        "search_success": found / max(1, len(eps)),
                        "dataset": float(len(dataset)),
                        "loss": float(np.mean(losses)) if losses else float("nan"),
                        "eval_bal64": ev["balanced_accuracy"]})
    return policy, codebook, history
