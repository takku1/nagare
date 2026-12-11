"""Rev15 task suite (uca-tests/unified-computational-architecture-rev15.md, §8).

Same 22-token vocabulary as rev14 (osc/tasks14.py): 0-7 values, 8-15 keys, 16 BLANK, 17 QUERY, 18-21 operators.
Every generator returns (x, y, at). SUITE maps a task name to (train_fn, eval_fn); eval_fn differs from
train_fn only for held-out / extrapolation tasks, where the validation set still comes from train_fn (§12).
"""
from __future__ import annotations

import torch

from .tasks14 import BLANK, OP0, OUT, PERMS, QUERY, VOCAB, binding_graded, compose, recall, transform, transform_perm

__all__ = ["VOCAB", "OUT", "SUITE", "binding_graded"]


def _pairs(n, P, g):
    keys = torch.stack([torch.randperm(8, generator=g)[:P] for _ in range(n)]) + 8
    vals = torch.stack([torch.randperm(8, generator=g)[:P] for _ in range(n)])
    x = torch.empty((n, 2 * P), dtype=torch.long)
    x[:, 0::2], x[:, 1::2] = keys, vals
    return x, keys, vals


def _col(t):
    return t.view(-1, 1)


def compose_chain(n, P, k, g):
    """pairs, QUERY, key, op_1..op_k -> (value + sum o) mod 8."""
    x0, keys, vals = _pairs(n, P, g)
    q = torch.randint(0, P, (n,), generator=g)
    ar = torch.arange(n)
    o = torch.randint(0, 4, (n, k), generator=g)
    x = torch.cat([x0, torch.full((n, 1), QUERY), _col(keys[ar, q]), OP0 + o], 1)
    return x, (vals[ar, q] + o.sum(1)) % 8, x.shape[1] // 2


def compose_chain_mixed(n, P, ks, g):
    k = ks[int(torch.randint(0, len(ks), (1,), generator=g))]
    return compose_chain(n, P, k, g)


def compose_distract(n, P, D, g):
    """pairs, QUERY, key, D distractors (BLANK or value tokens), op -> (value + o) mod 8."""
    x0, keys, vals = _pairs(n, P, g)
    q = torch.randint(0, P, (n,), generator=g)
    ar = torch.arange(n)
    o = torch.randint(0, 4, (n,), generator=g)
    d = torch.where(torch.rand(n, D, generator=g) < 0.5, torch.full((n, D), BLANK),
                    torch.randint(0, 8, (n, D), generator=g))
    x = torch.cat([x0, torch.full((n, 1), QUERY), _col(keys[ar, q]), d, _col(OP0 + o)], 1)
    return x, (vals[ar, q] + o) % 8, x.shape[1] // 2


def compose_kk(n, P, g):
    """pairs, QUERY, key_a, key_b, op -> (value(key_b) + o) mod 8: the register must update on the second key."""
    x0, keys, vals = _pairs(n, P, g)
    a = torch.randint(0, P, (n,), generator=g)
    b = (a + 1 + torch.randint(0, P - 1, (n,), generator=g)) % P
    ar = torch.arange(n)
    o = torch.randint(0, 4, (n,), generator=g)
    x = torch.cat([x0, torch.full((n, 1), QUERY), _col(keys[ar, a]), _col(keys[ar, b]), _col(OP0 + o)], 1)
    return x, (vals[ar, b] + o) % 8, x.shape[1] // 2


def role(n, P, g):
    """Same token, different role (§8.3): [flag], pairs, QUERY, key_a, key_b.
    flag OP0 -> answer value(key_a) (hold on key_b); flag OP0+1 -> value(key_b) (update on key_b).
    A gate that sees only the current token cannot tell the two roles of key_b apart."""
    x0, keys, vals = _pairs(n, P, g)
    a = torch.randint(0, P, (n,), generator=g)
    b = (a + 1 + torch.randint(0, P - 1, (n,), generator=g)) % P
    f = torch.randint(0, 2, (n,), generator=g)
    ar = torch.arange(n)
    x = torch.cat([_col(OP0 + f), x0, torch.full((n, 1), QUERY), _col(keys[ar, a]), _col(keys[ar, b])], 1)
    y = torch.where(f == 0, vals[ar, a], vals[ar, b])
    return x, y, x.shape[1] // 2


def pipeline(n, P, D, g):
    """Interleaved operations in one sequence (§8.4): bind P pairs, hold over D blanks, retrieve by key,
    then transform -> (value + o) mod 8."""
    x0, keys, vals = _pairs(n, P, g)
    q = torch.randint(0, P, (n,), generator=g)
    ar = torch.arange(n)
    o = torch.randint(0, 4, (n,), generator=g)
    x = torch.cat([x0, torch.full((n, D), BLANK), torch.full((n, 1), QUERY), _col(keys[ar, q]), _col(OP0 + o)], 1)
    return x, (vals[ar, q] + o) % 8, 2 * P + D // 2


HELD = {(0, 1), (1, 2), (2, 3), (3, 0)}          # held-out operator pairs (o1, o2) for transform_perm (§8.5)


def transform_perm_split(n, delay, g, held):
    out_x, out_y, need = [], [], n
    while need > 0:
        x, y, at = transform_perm(2 * need + 8, delay, g)
        o1, o2 = x[:, -2] - OP0, x[:, -1] - OP0
        m = torch.tensor([((int(a), int(b)) in HELD) == held for a, b in zip(o1, o2)])
        out_x.append(x[m][:need]); out_y.append(y[m][:need]); need -= int(m.sum().clamp(max=need))
    return torch.cat(out_x), torch.cat(out_y), at


def _same(f):
    return (f, f)


SUITE = {
    # rev14 tasks (unchanged)
    "recall120": _same(lambda n, g: recall(n, 120, g)),
    "transform20": _same(lambda n, g: transform(n, 20, g)),
    "transform_perm20": _same(lambda n, g: transform_perm(n, 20, g)),
    "compose2": _same(lambda n, g: compose(n, 2, g)),
    "compose2_opkey": _same(lambda n, g: compose(n, 2, g, "op_key")),
    **{f"bg{P}": _same(lambda n, g, P=P: binding_graded(n, P, g)) for P in range(1, 9)},
    # gate / control tests (§8.3)
    **{f"chain{k}": _same(lambda n, g, k=k: compose_chain(n, 2, k, g)) for k in (1, 2, 4, 8)},
    **{f"distract{D}": _same(lambda n, g, D=D: compose_distract(n, 2, D, g)) for D in (4, 16, 64)},
    "kk": _same(lambda n, g: compose_kk(n, 3, g)),
    "role": _same(lambda n, g: role(n, 3, g)),
    # interleaved operations (§8.4)
    "pipeline40": _same(lambda n, g: pipeline(n, 3, 40, g)),
    # generalization (§8.5): train on one distribution, evaluate on another
    "tp_heldout": (lambda n, g: transform_perm_split(n, 20, g, False), lambda n, g: transform_perm_split(n, 20, g, True)),
    "recall120to240": (lambda n, g: recall(n, 120, g), lambda n, g: recall(n, 240, g)),
    "chain12to4": (lambda n, g: compose_chain_mixed(n, 2, (1, 2), g), lambda n, g: compose_chain(n, 2, 4, g)),
    "chain12to8": (lambda n, g: compose_chain_mixed(n, 2, (1, 2), g), lambda n, g: compose_chain(n, 2, 8, g)),
    "chain16": _same(lambda n, g: compose_chain(n, 2, 16, g)),
    "recallmix240": (lambda n, g: recall(n, 60 + int(torch.randint(0, 121, (1,), generator=g)), g),
                     lambda n, g: recall(n, 240, g)),
}

# Joint (multitask) training sets (§8.6): one checkpoint, one batch of one task per step, round robin.
MULTI = {
    "core6": ["recall120", "bg4", "transform20", "transform_perm20", "compose2", "compose2_opkey"],
}
