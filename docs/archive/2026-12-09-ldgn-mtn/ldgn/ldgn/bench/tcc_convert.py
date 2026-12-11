"""Bridge between TCC Token episodes and integer sequences (LDGN-Bench v1).

Same episodes, same targets, same seeds for LDGN (Tokens) and plain baselines
(integer ids) — apples-to-apples comparison. Also builds Token-program recall
episodes (WRITE/QUERY) mirroring seq_tasks mqar/repeated_key/delayed_recall.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from ldgn.tasks import Episode
from ldgn.types import NUM_KEYS, NUM_VALUES, Token, TokenType

# Integer codec for TCC tokens. Fields packed as:
# CONFIG: [0, period_idx] | EVENT: [1] | WRITE: [2, key, value]
# ARM: [3] | QUERY: [4, key, residue]
PERIODS = [8, 13, 19]


def tcc_episode_to_ids(ep: Episode) -> List[int]:
    out: List[int] = []
    for tok in ep.tokens:
        if tok.token_type == TokenType.CONFIG:
            out += [0, PERIODS.index(tok.period if tok.period is not None else 8)]
        elif tok.token_type == TokenType.EVENT:
            out += [1]
        elif tok.token_type == TokenType.WRITE:
            out += [2, int(tok.key), int(tok.value)]
        elif tok.token_type == TokenType.ARM:
            out += [3]
        elif tok.token_type == TokenType.QUERY:
            out += [4, int(tok.key), int(tok.residue) if tok.residue is not None else 0]
    return out


def recall_to_ids(ep: Episode) -> List[int]:
    """Recall Token program -> integer ids: WRITE=[2,key,value], QUERY=[4,key]."""
    out: List[int] = []
    for tok in ep.tokens:
        if tok.token_type == TokenType.WRITE:
            out += [2, int(tok.key), int(tok.value)]
        elif tok.token_type == TokenType.QUERY:
            out += [4, int(tok.key)]
    return out


def tcc_episodes_to_matrix(eps: List[Episode], pad: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    seqs = [tcc_episode_to_ids(ep) for ep in eps]
    L = max(len(s) for s in seqs)
    x = np.full((len(seqs), L), pad, dtype=np.int64)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = s
    return x, np.asarray([ep.target for ep in eps], dtype=np.int64)


def build_recall_episodes(n_pairs: int, n: int, seed: int, mode: str = "mqar",
                          n_keys: int = 8, delay: int = 0) -> List[Episode]:
    """Token-program recall episodes. mode: mqar | repeated_key | delayed_recall."""
    from ldgn.tasks import OracleAudit

    rng = np.random.default_rng(seed)
    eps: List[Episode] = []
    for i in range(n):
        if mode == "delayed_recall":
            v = int(rng.integers(0, NUM_VALUES))
            toks = [Token(TokenType.WRITE, key=0, value=v)]
            # Distractors write to non-target keys 1..NUM_KEYS-1 in rotation.
            # (key 7 was invalid for the 4-key machine and made every LDGN
            # episode fail with exec_error before any memory question arose.)
            toks += [Token(TokenType.WRITE, key=1 + (j % (NUM_KEYS - 1)),
                          value=int(rng.integers(0, NUM_VALUES)))
                     for j in range(delay)]
            toks.append(Token(TokenType.QUERY, key=0))
            target, writes = v, [(0, 0, v)]
        else:
            keys = rng.integers(0, 4 if mode == "repeated_key" else n_keys, size=n_pairs)
            vals = rng.integers(0, NUM_VALUES, size=n_pairs)
            toks = [Token(TokenType.WRITE, key=int(k), value=int(v)) for k, v in zip(keys, vals)]
            qk = int(rng.choice(keys))  # always a written key: target well-defined
            toks.append(Token(TokenType.QUERY, key=qk))
            mem: Dict[int, int] = {}
            writes = []
            for idx, t in enumerate(toks):
                if t.token_type == TokenType.WRITE:
                    mem[int(t.key)] = int(t.value)
                    writes.append((idx, int(t.key), int(t.value)))
            target = mem[qk]
        audit = OracleAudit(answer=target, dest_writes=[], all_writes=writes,
                            timer_completions=0, arm_activations=0)
        eps.append(Episode(episode_id=i, task=f"RECALL-{mode}", length=len(toks),
                           tokens=tuple(toks), target=target, audit=audit))
    return eps


def recall_oracle_action(w, task: str = "RECALL") -> int:
    """Oracle trace for pure recall episodes: WRITE->OVERWRITE, QUERY->UNBIND/CLEANUP/EMIT."""
    from ldgn.traces import (ID_CLEANUP, ID_EMIT_VAL, ID_NOOP, ID_OVERWRITE_X, ID_STOP,
                             ID_UNBIND_X)
    tt = w.x.token_type
    b = w.b
    if tt == TokenType.WRITE:
        return ID_OVERWRITE_X if b == 0 else ID_STOP
    if tt == TokenType.QUERY:
        if b == 0:
            return ID_UNBIND_X
        if b == 1:
            return ID_CLEANUP
        return ID_EMIT_VAL
    if tt == TokenType.CONFIG:
        from ldgn.traces import ID_LOAD_CONFIG
        return ID_LOAD_CONFIG if b == 0 else ID_STOP
    return ID_NOOP if b == 0 else ID_STOP
