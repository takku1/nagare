"""Rev15 task suite (uca-tests/unified-computational-architecture-rev15.md, §8).

Same 22-token vocabulary as rev14 (osc/tasks14.py): 0-7 values, 8-15 keys, 16 BLANK, 17 QUERY, 18-21 operators.
Every generator returns (x, y, at). SUITE maps a task name to (train_fn, eval_fn); eval_fn differs from
train_fn only for held-out / extrapolation tasks, where the validation set still comes from train_fn (§12).
"""
from __future__ import annotations

import os

import torch

from .tasks_base import BLANK, OP0, OUT, PERMS, QUERY, VOCAB, binding_graded, compose, recall, transform, transform_perm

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


HELD_DEV = {(0, 1), (1, 2), (2, 3), (3, 0)}      # held-out operator pairs used throughout development (§8.5)
# Reserved for confirmation: development never measured generalization to these pairs (they were trained on).
# NAGARE_HELD=conf makes them the held-out set for training and testing alike.
HELD_CONF = {(1, 0), (2, 1), (3, 2), (0, 3)}
HELD = HELD_CONF if os.environ.get("NAGARE_HELD") == "conf" else HELD_DEV


def transform_perm_split(n, delay, g, held):
    out_x, out_y, need = [], [], n
    while need > 0:
        x, y, at = transform_perm(2 * need + 8, delay, g)
        o1, o2 = x[:, -2] - OP0, x[:, -1] - OP0
        m = torch.tensor([((int(a), int(b)) in HELD) == held for a, b in zip(o1, o2)])
        out_x.append(x[m][:need]); out_y.append(y[m][:need]); need -= int(m.sum().clamp(max=need))
    return torch.cat(out_x), torch.cat(out_y), at


MIX_D = (0, 1, 2, 4, 8, 16, 32, 64)     # one D per batch for distractmix
NULL = VOCAB                             # input-free step inside a sequence (RDM media only: drive d = 0)


def _pick(seq, g):
    return seq[int(torch.randint(0, len(seq), (1,), generator=g))]


def _filler(n, D, g, kinds=("blank", "value")):
    """D filler tokens per row; each position independently one of `kinds` (blank / value / null)."""
    opts = []
    if "blank" in kinds: opts.append(torch.full((n, D), BLANK))
    if "value" in kinds: opts.append(torch.randint(0, 8, (n, D), generator=g))
    if "null" in kinds: opts.append(torch.full((n, D), NULL))
    which = torch.randint(0, len(opts), (n, D), generator=g)
    out = opts[0].clone()
    for i, o in enumerate(opts[1:], 1):
        out = torch.where(which == i, o, out)
    return out


def hold(n, P, D, g, kinds=("blank", "value")):
    """compose_distract with a choice of filler: pairs, QUERY, key, D fillers, op -> (value + o) mod 8."""
    x0, keys, vals = _pairs(n, P, g)
    q = torch.randint(0, P, (n,), generator=g)
    ar = torch.arange(n)
    o = torch.randint(0, 4, (n,), generator=g)
    x = torch.cat([x0, torch.full((n, 1), QUERY), _col(keys[ar, q]), _filler(n, D, g, kinds), _col(OP0 + o)], 1)
    return x, (vals[ar, q] + o) % 8, x.shape[1] // 2


def reselect(n, P, D, g, kinds=("blank", "value")):
    """Release and reselection without resetting S: pairs, QUERY, k_a, D/2 fillers, QUERY, k_b (k_b != k_a),
    D/2 fillers, op -> (value(k_b) + o) mod 8. Stale answer: (value(k_a) + o) mod 8."""
    x0, keys, vals = _pairs(n, P, g)
    qa = torch.randint(0, P, (n,), generator=g)
    qb = (qa + 1 + torch.randint(0, P - 1, (n,), generator=g)) % P
    ar = torch.arange(n)
    o = torch.randint(0, 4, (n,), generator=g)
    h = D // 2
    x = torch.cat([x0, torch.full((n, 1), QUERY), _col(keys[ar, qa]), _filler(n, h, g, kinds),
                   torch.full((n, 1), QUERY), _col(keys[ar, qb]), _filler(n, D - h, g, kinds), _col(OP0 + o)], 1)
    return x, (vals[ar, qb] + o) % 8, x.shape[1] // 2


def bindperm(n, P, g, held, gap=0):
    """Binding then two non-commuting operators: pairs, QUERY, key, op_a, op_b -> perm_b(perm_a(value)).
    perm_a(value) is a new intermediate never stored. held=True draws only (a, b) in HELD (unseen combinations)."""
    from .tasks_base import PERMS
    out_x, out_y, need = [], [], n
    while need > 0:
        m_ = 4 * need + 8
        x0, keys, vals = _pairs(m_, P, g)
        q = torch.randint(0, P, (m_,), generator=g)
        ar = torch.arange(m_)
        a, b = torch.randint(0, 4, (m_,), generator=g), torch.randint(0, 4, (m_,), generator=g)
        x = torch.cat([x0, torch.full((m_, 1), QUERY), _col(keys[ar, q]), torch.full((m_, gap), NULL).long(),
                       _col(OP0 + a), _col(OP0 + b)], 1)
        y = PERMS[b, PERMS[a, vals[ar, q]]]
        keep = torch.tensor([((int(i), int(j)) in HELD) == held for i, j in zip(a, b)])
        out_x.append(x[keep][:need]); out_y.append(y[keep][:need]); need -= int(keep.sum().clamp(max=need))
    return torch.cat(out_x), torch.cat(out_y), 0


def bindperm2(n, P, g, held, gap=4, gap2=4):
    """Retrieve -> hold -> transform -> recommit -> transform (theory §8.5, composition depends on holding new results):
    pairs, QUERY, key, gap x NULL, op_a, gap2 x NULL, op_b -> perm_b(perm_a(value)). The intermediate perm_a(value) is
    never stored and must survive gap2 input-free steps before op_b acts on it. Same HELD operator pairs as bindperm."""
    from .tasks_base import PERMS
    out_x, out_y, need = [], [], n
    while need > 0:
        m_ = 4 * need + 8
        x0, keys, vals = _pairs(m_, P, g)
        q = torch.randint(0, P, (m_,), generator=g)
        ar = torch.arange(m_)
        a, b = torch.randint(0, 4, (m_,), generator=g), torch.randint(0, 4, (m_,), generator=g)
        x = torch.cat([x0, torch.full((m_, 1), QUERY), _col(keys[ar, q]), torch.full((m_, gap), NULL).long(),
                       _col(OP0 + a), torch.full((m_, gap2), NULL).long(), _col(OP0 + b)], 1)
        y = PERMS[b, PERMS[a, vals[ar, q]]]
        keep = torch.tensor([((int(i), int(j)) in HELD) == held for i, j in zip(a, b)])
        out_x.append(x[keep][:need]); out_y.append(y[keep][:need]); need -= int(keep.sum().clamp(max=need))
    return torch.cat(out_x), torch.cat(out_y), 0


def bindperm1(n, P, g, gap=4):
    """One operator: pairs, QUERY, key, gap x NULL, op_a -> a(value). Supervises the intermediate that bindperm2
    never names, so each operator can be learned as a function of the held value (not of the operator pair)."""
    from .tasks_base import PERMS
    x0, keys, vals = _pairs(n, P, g)
    q = torch.randint(0, P, (n,), generator=g)
    ar = torch.arange(n)
    a = torch.randint(0, 4, (n,), generator=g)
    x = torch.cat([x0, torch.full((n, 1), QUERY), _col(keys[ar, q]), torch.full((n, gap), NULL).long(), _col(OP0 + a)], 1)
    return x, PERMS[a, vals[ar, q]], 0


def composemix(n, g):
    """Half single-operator trials (any operator), half two-operator trials on the 12 trained pairs. Sequences are
    padded with leading NULLs to one length (single ops are 5 steps shorter)."""
    if bool(torch.rand(1, generator=g) < 0.5):
        x, y, _ = bindperm1(n, 2, g)
        x = torch.cat([torch.full((n, 5), NULL).long(), x], 1)
        return x, y, 0
    return bindperm2(n, 2, g, False)


def compose_errors(x, pred, P=2):
    """Classify bindperm / bindperm2 answers. Ops are the last OP tokens; categories in priority order:
    correct b(a(v)) / stale_intermediate a(v) / skipped_first b(v) (op_b on the original, not the intermediate) /
    wrong_order a(b(v)) / original v / other. Counts are fractions of all trials."""
    from .tasks_base import PERMS
    ar = torch.arange(x.shape[0])
    keys, vals = x[:, 0:2 * P:2], x[:, 1:2 * P:2]
    q = (keys == x[:, 2 * P + 1][:, None]).float().argmax(1)
    v = vals[ar, q]
    isop = (x >= OP0) & (x < OP0 + 4)
    pos = torch.arange(x.shape[1])[None].expand_as(x)
    ia = torch.where(isop, pos, -1).topk(2, 1).values                      # last two operator positions
    b_, a_ = x[ar, ia[:, 0]] - OP0, x[ar, ia[:, 1]] - OP0
    cats = [("correct", PERMS[b_, PERMS[a_, v]]), ("stale_intermediate", PERMS[a_, v]), ("skipped_first", PERMS[b_, v]),
            ("wrong_order", PERMS[a_, PERMS[b_, v]]), ("original", v)]
    left = torch.ones_like(pred, dtype=torch.bool)
    out = {}
    for name, t in cats:
        hit = left & pred.eq(t)
        out[name] = float(hit.float().mean()); left &= ~hit
    out["other"] = float(left.float().mean())
    return out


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
    # Sprint 3 (theory §4.4, §8.1): tag-margin curve (P pairs at fixed D) and mixed-D training
    **{f"distractP{P}_{D}": _same(lambda n, g, P=P, D=D: compose_distract(n, P, D, g)) for P in (2, 3, 4, 6, 8) for D in (0, 16)},
    # Sprint 3 rebuild (review 2026-12-10): mixed P, variable fillers incl. input-free, reselection, non-commuting ops
    "distractPmix": (lambda n, g: compose_distract(n, _pick((2, 3, 4), g), 16, g), lambda n, g: compose_distract(n, 2, 16, g)),
    "holdmix": (lambda n, g: hold(n, _pick((2, 3, 4), g), _pick(MIX_D, g), g, ("blank", "value", "null")),
                lambda n, g: hold(n, 2, 16, g)),
    "reselectmix": (lambda n, g: (reselect(n, _pick((2, 3, 4), g), 16, g) if bool(torch.rand(1, generator=g) < 0.5)
                                  else compose_distract(n, _pick((2, 3, 4), g), 16, g)),
                    lambda n, g: reselect(n, 2, 16, g)),
    "bindperm": (lambda n, g: bindperm(n, 2, g, False), lambda n, g: bindperm(n, 2, g, True)),
    # protocol fix (Sprint 4): 4 input-free steps between key and operators, so a 4-step write window after
    # retrieval no longer lands on the operator steps
    "bindpermg": (lambda n, g: bindperm(n, 2, g, False, gap=4), lambda n, g: bindperm(n, 2, g, True, gap=4)),
    "bindperm2g": (lambda n, g: bindperm2(n, 2, g, False), lambda n, g: bindperm2(n, 2, g, True)),
    # Core report §5 (timing dependence + one checkpoint for every capability): mixed delays incl. D = 0
    "distractPDmix": (lambda n, g: compose_distract(n, _pick((2, 3, 4), g), _pick((0, 4, 16, 32), g), g),
                      lambda n, g: compose_distract(n, 2, 0, g)),
    "reselectDmix": (lambda n, g: (reselect(n, _pick((2, 3, 4), g), _pick((0, 8, 16, 32), g), g)
                                   if bool(torch.rand(1, generator=g) < 0.5)
                                   else compose_distract(n, _pick((2, 3, 4), g), _pick((0, 4, 16, 32), g), g)),
                     lambda n, g: reselect(n, 2, 0, g)),
    "bindperm1g": _same(lambda n, g: bindperm1(n, 2, g)),
    "composemix": (composemix, lambda n, g: bindperm2(n, 2, g, True)),
    "unifiedmix": (lambda n, g: (SUITE["reselectDmix"][0](n, g) if bool(torch.rand(1, generator=g) < 0.6)
                                 else bindperm2(n, 2, g, False)),
                   lambda n, g: bindperm2(n, 2, g, True)),
    "distractmix": (lambda n, g: compose_distract(n, 2, int(MIX_D[int(torch.randint(0, len(MIX_D), (1,), generator=g))]), g),
                    lambda n, g: compose_distract(n, 2, 16, g)),
    # capacity transfer (Stage 01): train on P in {2,3,4} (one P per batch), evaluate beyond training at P = 6 and 8
    "bgcap": (lambda n, g: binding_graded(n, 2 + int(torch.randint(0, 3, (1,), generator=g)), g),
              lambda n, g: binding_graded(n, 6, g)),
    "recallmix240": (lambda n, g: recall(n, 60 + int(torch.randint(0, 121, (1,), generator=g)), g),
                     lambda n, g: recall(n, 240, g)),
}

# Joint (multitask) training sets (§8.6): one checkpoint, one batch of one task per step, round robin.
MULTI = {
    "core6": ["recall120", "bg4", "transform20", "transform_perm20", "compose2", "compose2_opkey"],
}
