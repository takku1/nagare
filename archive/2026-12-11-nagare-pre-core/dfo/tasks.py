"""Standalone token contract and episode generators (nagare-dfo spec §03 token contract, §04 tasks).

u in R^41: 5 role bits (BIND, QUERY, DISTRACTOR, BLANK, ANSWER) | 16 key bits | 16 value bits | 4 operator bits.
BLANK is u = 0 with mask 1 (its role bit is reserved, never set); padding is u = 0 with mask 0.
Targets are -1 except at ANSWER positions. No answer value ever enters u.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ROLE = dict(BIND=0, QUERY=1, DISTRACTOR=2, BLANK=3, ANSWER=4)
K0, V0, O0, U_DIM = 5, 21, 37, 41
NK = NV = 16
TRAIN_SEED, EVAL_SEED = 1_000, 2_000_000        # disjoint stream roots: train seed+s, eval seed+s


def stream(kind: str, seed: int) -> np.random.Generator:
    """Disjoint RNG streams for training and evaluation episodes (one per development/confirmation seed)."""
    root = TRAIN_SEED if kind == "train" else EVAL_SEED
    return np.random.Generator(np.random.PCG64([root, seed]))


@dataclass
class Batch:
    u: np.ndarray        # (B, L, 41) float32
    mask: np.ndarray     # (B, L) float32, 1 = real step, 0 = padding
    y: np.ndarray        # (B, L) int64, -1 = no target
    meta: list           # per-episode dicts (offline bookkeeping only, never fed to the model)


def tok(role=None, key=None, val=None, op=None) -> np.ndarray:
    u = np.zeros(U_DIM, np.float32)
    if role is not None and role != "BLANK":
        u[ROLE[role]] = 1
    if key is not None:
        u[K0 + key] = 1
    if val is not None:
        u[V0 + val] = 1
    if op is not None:
        u[O0 + op] = 1
    return u


def _pack(eps: list) -> Batch:
    L = max(len(e[0]) for e in eps)
    B = len(eps)
    u = np.zeros((B, L, U_DIM), np.float32)
    mask = np.zeros((B, L), np.float32)
    y = -np.ones((B, L), np.int64)
    for b, (us, ys, _) in enumerate(eps):
        u[b, :len(us)] = us
        mask[b, :len(us)] = 1
        y[b, :len(ys)] = ys
    return Batch(u, mask, y, [e[2] for e in eps])


def _bind_tokens(keys, vals, binding):
    out = []
    for k, v in zip(keys, vals):
        if binding == "atomic":
            out.append(tok("BIND", k, v))
        elif binding == "two_token":                    # key-driven activity precedes the value drive
            out += [tok("BIND", key=k), tok("BIND", val=v)]
        else:
            raise ValueError(binding)
    return out


def selection_episode(rng, P, D, *, queries=2, filler="distractor", binding="atomic", unbound_only=False):
    """BIND x P -> QUERY(k1) -> filler x D -> ANSWER [-> QUERY(k2) -> filler x D -> ANSWER].
    Keys and values are distinct within an episode, drawn from disjoint 16-element pools."""
    keys = rng.choice(NK, P, replace=False)
    vals = rng.choice(NV, P, replace=False)
    q = rng.choice(P, queries, replace=False)
    us = _bind_tokens(keys, vals, binding)
    ys = [-1] * len(us)
    pool = np.setdiff1d(np.arange(NV), vals) if unbound_only else np.arange(NV)
    for qi in q:
        us.append(tok("QUERY", key=int(keys[qi]))); ys.append(-1)
        for _ in range(D):
            us.append(tok("DISTRACTOR", val=int(rng.choice(pool))) if filler == "distractor" else tok("BLANK"))
            ys.append(-1)
        us.append(tok("ANSWER")); ys.append(int(vals[qi]))
    meta = dict(P=P, D=D, keys=keys.tolist(), vals=vals.tolist(), queried=[int(i) for i in q])
    return np.stack(us), ys, meta


def selection_batch(rng, n, Ps=(2, 3, 4), Ds=(0, 4, 8, 16), **kw) -> Batch:
    """Training mixture: P and D drawn uniformly and independently per episode."""
    return _pack([selection_episode(rng, int(rng.choice(Ps)), int(rng.choice(Ds)), **kw) for _ in range(n)])


def episode_length(P, D, queries=2, binding="atomic"):
    return P * (2 if binding == "two_token" else 1) + queries * (D + 2)


# --- composition ---------------------------------------------------------------------------------------------
OPS = (lambda x: (x + 1) % 16, lambda x: x ^ 3, lambda x: (3 * x) % 16, lambda x: x ^ 8)
HELD_OUT_PAIRS = ((0, 1), (1, 0), (0, 2), (2, 0))


def compose_ops(x, ops):
    for o in ops:
        x = OPS[o](x)
    return x


def train_pairs():
    return [(a, b) for a in range(4) for b in range(4) if (a, b) not in HELD_OUT_PAIRS]


def composition_episode(rng, P, D, ops, *, final_only=None, binding="atomic"):
    """BIND x P, QUERY(key), then for each op: OP, filler x D, ANSWER. Target after op j: v_j = f_j(v_{j-1}).
    final_only: None (all ANSWERs supervised), "mask" (intermediate ANSWER kept, loss masked),
    "blank" (intermediate ANSWER replaced by BLANK, same length)."""
    keys = rng.choice(NK, P, replace=False)
    vals = rng.choice(NV, P, replace=False)
    qi = int(rng.integers(P))
    us = _bind_tokens(keys, vals, binding)
    ys = [-1] * len(us)
    us.append(tok("QUERY", key=int(keys[qi]))); ys.append(-1)
    v = int(vals[qi])
    chain = [v]
    for j, o in enumerate(ops):
        v = OPS[o](v)
        chain.append(v)
        us.append(tok(op=o)); ys.append(-1)
        for _ in range(D):
            us.append(tok("DISTRACTOR", val=int(rng.integers(16)))); ys.append(-1)
        last = j == len(ops) - 1
        if not last and final_only == "blank":
            us.append(tok("BLANK")); ys.append(-1)
        else:
            us.append(tok("ANSWER")); ys.append(v if (last or final_only is None) else -1)
    return np.stack(us), ys, dict(P=P, D=D, ops=list(ops), chain=chain)


def order_sensitive(a, b, x) -> bool:
    return compose_ops(x, (a, b)) != compose_ops(x, (b, a))
