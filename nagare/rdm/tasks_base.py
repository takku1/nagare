"""Shared task generators (inherited from UCA rev14). 22 tokens: 0-7 values, 8-15 keys, 16 BLANK, 17 QUERY, 18-21 operators.
Targets in 0-7.

Every generator returns (x, y, at), where `at` is the mid-sequence intervention position.
binding_graded can also return swap twins for pair-correct scoring (§14.3)."""
from __future__ import annotations

import itertools

import torch

VOCAB, OUT = 22, 8
BLANK, QUERY, OP0 = 16, 17, 18


def recall(n, delay, g, distract=0.0):
    s = torch.randint(0, 8, (n,), generator=g)
    x = torch.full((n, delay + 2), BLANK, dtype=torch.long)
    if distract > 0:
        m = torch.rand(n, delay, generator=g) < distract
        x[:, 1:-1] = torch.where(m, torch.randint(0, 8, (n, delay), generator=g), x[:, 1:-1])
    x[:, 0] = s
    x[:, -1] = QUERY
    return x, s, (delay + 2) // 2


def transform(n, delay, g):
    s = torch.randint(0, 8, (n,), generator=g)
    o = torch.randint(0, 4, (n,), generator=g)
    x = torch.full((n, delay + 3), BLANK, dtype=torch.long)
    x[:, 0], x[:, -2], x[:, -1] = s, QUERY, OP0 + o
    return x, (s + o) % 8, (delay + 3) // 2


def _perms():
    """4 fixed permutations of 0..7, pairwise non-commuting (searched with a fixed seed)."""
    g = torch.Generator().manual_seed(1234)
    while True:
        P = [torch.randperm(8, generator=g) for _ in range(4)]
        if all(not torch.equal(a[b], b[a]) for a, b in itertools.combinations(P, 2)):
            return torch.stack(P)


PERMS = _perms()


def transform_perm(n, delay, g):
    s = torch.randint(0, 8, (n,), generator=g)
    o1, o2 = torch.randint(0, 4, (n,), generator=g), torch.randint(0, 4, (n,), generator=g)
    x = torch.full((n, delay + 4), BLANK, dtype=torch.long)
    x[:, 0], x[:, -3], x[:, -2], x[:, -1] = s, QUERY, OP0 + o1, OP0 + o2
    y = PERMS[o2, PERMS[o1, s]]
    return x, y, (delay + 4) // 2


def binding_graded(n, P, g, twins=False):
    """P (key, value) pairs, distinct keys and distinct values, QUERY, key -> value.
    twins=True returns (x, y, x2, y2, at): x2 swaps the queried pair's value with another pair's."""
    keys = torch.stack([torch.randperm(8, generator=g)[:P] for _ in range(n)]) + 8
    vals = torch.stack([torch.randperm(8, generator=g)[:P] for _ in range(n)])
    q = torch.randint(0, P, (n,), generator=g)
    ar = torch.arange(n)

    def build(v):
        x = torch.empty((n, 2 * P + 2), dtype=torch.long)
        x[:, 0:2 * P:2], x[:, 1:2 * P:2] = keys, v
        x[:, -2], x[:, -1] = QUERY, keys[ar, q]
        return x
    x, y = build(vals), vals[ar, q]
    if not twins:
        return x, y, P
    if P == 1:
        return x, y, x, y, P
    j = (q + 1 + torch.randint(0, P - 1, (n,), generator=g)) % P
    v2 = vals.clone()
    v2[ar, q], v2[ar, j] = vals[ar, j], vals[ar, q]
    return x, y, build(v2), v2[ar, q], P


def compose(n, P, g, order="key_op"):
    """P pairs, QUERY, key, operator -> (value + o) mod 8 (§16). order='op_key' puts the operator first."""
    x0, y0, _ = binding_graded(n, P, g)
    o = torch.randint(0, 4, (n,), generator=g)
    key = x0[:, -1]
    x = torch.cat([x0[:, :-1], torch.empty((n, 2), dtype=torch.long)], 1)
    if order == "key_op":
        x[:, -2], x[:, -1] = key, OP0 + o
    else:
        x[:, -2], x[:, -1] = OP0 + o, key
    return x, (y0 + o) % 8, P


TASKS = {
    "recall60": lambda n, g: recall(n, 60, g),
    "recall120": lambda n, g: recall(n, 120, g),
    "transform20": lambda n, g: transform(n, 20, g),
    "transform_perm20": lambda n, g: transform_perm(n, 20, g),
    "bg1": lambda n, g: binding_graded(n, 1, g),
    "bg2": lambda n, g: binding_graded(n, 2, g),
    "bg3": lambda n, g: binding_graded(n, 3, g),
    "bg4": lambda n, g: binding_graded(n, 4, g),
    "compose2": lambda n, g: compose(n, 2, g),
    "compose2_opkey": lambda n, g: compose(n, 2, g, "op_key"),
}
