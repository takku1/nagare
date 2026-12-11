"""Rev8 framework change: endogenous obligation construction by exact inversion.

Given only a target polynomial G, choose an outer step (op, x, position); the
runtime computes the residual obligation for the inner value exactly (G - x,
G + x, x - G, or G / x when x divides G). The residual becomes a new obligation,
recursively, until it is an input or a primitive of inputs. Every step is exact
(UCA-Core semantics), so a found derivation is correct by construction and is
re-verified by the terminal contract anyway.
"""
from __future__ import annotations

import itertools

from . import fabric as F

INPUTS = F.INPUTS


def key(p):
    return tuple(sorted(p.items()))


def pdiv_var(p, i):
    """Exact division by input variable i, or None if not divisible."""
    out = {}
    for m, c in p.items():
        if m[i] == 0:
            return None
        e = list(m); e[i] -= 1
        out[tuple(e)] = c
    return out


P = {k: F.pvar(i) for i, k in enumerate(INPUTS)}


def primitive_table():
    """poly -> (op, x, y) for every one-step primitive over inputs."""
    t = {}
    for op, x, y in itertools.product(F.OPN, INPUTS, INPUTS):
        t.setdefault(key(F.POPS[op](P[x], P[y])), (op, x, y))
    return t


PRIM = primitive_table()
LEAF = {key(P[x]): x for x in INPUTS}


def outer_steps():
    """(op, x, inner_position) with residual function; abstracts the generator's
    outer candidates out = op(inner, x) / op(x, inner)."""
    steps = []
    for x in INPUTS:
        steps.append(("add", x, 0, lambda G, x=x: F.padd(G, P[x], -1)))
        steps.append(("sub", x, 0, lambda G, x=x: F.padd(G, P[x], +1)))      # inner - x = G
        steps.append(("sub", x, 1, lambda G, x=x: F.padd(P[x], G, -1)))      # x - inner = G
        steps.append(("mul", x, 0, lambda G, x=x, i=INPUTS.index(x): pdiv_var(G, i)))
    return steps


STEPS = outer_steps()


def decompose(G, depth=2, order=None):
    """Return (derivation, residual_checks). derivation is a list of steps from
    innermost; order optionally ranks STEPS (a learned or heuristic ranking)."""
    checks = 0
    k = key(G)
    if k in LEAF:
        return [("leaf", LEAF[k])], 1
    if k in PRIM:
        return [PRIM[k]], 1
    if depth <= 1:
        return None, 1
    for s in (order or STEPS):
        op, x, pos, res = s
        R = res(G)
        checks += 1
        if R is None:
            continue
        sub, c = decompose(R, depth - 1)
        checks += c
        if sub is not None:
            return sub + [(op, x, pos)], checks
    return None, checks


def to_actions(der):
    """Map a depth-2 derivation onto (t0_action, out_action) for the runtime."""
    if len(der) == 1:
        if der[0][0] == "leaf":   # goal equals an input: no identity op, so out = (x - x) + x
            x = der[0][1]
            return ("sub", x, x), ("add", "t0", x)
        return None, der[0]
    inner, (op, x, pos) = der[0], der[1]
    out = (op, "t0", x) if pos == 0 else (op, x, "t0")
    if inner[0] == "leaf":        # inner value is an input itself
        return None, (op, inner[1], x) if pos == 0 else (op, x, inner[1])
    return inner, out
