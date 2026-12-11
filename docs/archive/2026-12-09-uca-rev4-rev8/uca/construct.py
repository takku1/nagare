"""Rev8 B4-poly: construct a derivation from the target polynomial alone.

The model observes only the goal's monomials and coefficients, never the
expression tree, so no intermediate obligation is supplied. Both slots are
produced by one central model (rev7 decision); acceptance is unchanged.
"""
from __future__ import annotations

import itertools
import time

import torch
from torch import nn

from . import fabric as F
from .fabric_token import _Base

EXP = 4          # exponents 0..3 per variable
COEF = 7         # coefficients clipped to -3..3
MONOS = [m for m in itertools.product(range(EXP), repeat=3) if sum(m) <= 3]


def clip(c):
    return max(-3, min(3, c)) + 3


class PolyRelational(_Base):
    """Monomial tokens -> slot-conditioned component attention (as F1)."""

    def __init__(self, d=32, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.names = F.action_vocab([])
        self.d = d
        self.ex = nn.ModuleList([nn.Embedding(EXP, d) for _ in range(3)])
        self.ec = nn.Embedding(COEF, d)
        self.zero = nn.Parameter(torch.randn(d) * 0.3)
        self.es = nn.Embedding(len(F.SLOTS), d)
        self.q = nn.Parameter(torch.randn(4, d) * 0.3)
        self.K = nn.Linear(d, d, bias=False)
        self.V = nn.Linear(d, d, bias=False)
        self.heads = nn.ModuleList([nn.Linear(2 * d, len(self.names))] +
                                   [nn.Linear(2 * d, len(F.SRCS)) for _ in range(3)])
        self.abst = nn.Parameter(torch.zeros(len(F.SLOTS)))

    def _tokens(self, task):
        p = task.goal_poly()
        if not p:
            return self.zero[None]
        ks = list(p)
        e = sum(self.ex[i](torch.tensor([k[i] for k in ks])) for i in range(3))
        return e + self.ec(torch.tensor([clip(p[k]) for k in ks]))

    def _wvec(self, task, mask=None, comm=None, shuffle_task=None):
        T = self._tokens(task)
        rows = []
        for i, _ in enumerate(F.SLOTS):
            s = self.es(torch.tensor(i))
            parts = []
            for j, h in enumerate(self.heads):
                att = torch.softmax(self.K(T) @ (self.q[j] + s) / self.d ** 0.5, 0)
                parts.append(h(torch.cat([att @ self.V(T), s])))
            rows.append(torch.cat([self.abst[i:i + 1]] + parts))
        return torch.stack(rows)


class PolyMLP(_Base):
    """Dense coefficient vector over all monomials of degree <= 3."""

    def __init__(self, H=128, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.names = F.action_vocab([])
        A = 1 + len(self.names) + 3 * len(F.SRCS)
        self.trunk = nn.Sequential(nn.Linear(len(MONOS), H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(H, A) for _ in F.SLOTS])

    def _wvec(self, task, mask=None, comm=None, shuffle_task=None):
        p = task.goal_poly()
        x = torch.tensor([float(max(-3, min(3, p.get(m, 0)))) for m in MONOS])
        h = self.trunk(x)
        return torch.stack([hd(h) for hd in self.heads])


# ---- economics (measured, rev5 cost provenance) --------------------------------
def enumerate_first(task):
    """Exhaustive search stopping at the first accepted derivation."""
    P = {k: F.pvar(i) for i, k in enumerate(F.INPUTS)}
    goal = task.goal_poly()
    checks = 0
    for c in F.generate(set(F.INPUTS), "out", []):
        if c[0] == "abstain":
            continue
        checks += 1
        if F._poly_of(c, P, {}) == goal:
            return (None, c), checks
    for t0 in F.generate(set(F.INPUTS), "t0", []):
        if t0[0] == "abstain":
            continue
        P2 = dict(P, t0=F._poly_of(t0, P, {}))
        for c in F.generate(set(F.SRCS), "out", []):
            if c[0] == "abstain" or "t0" not in c[1:]:
                continue
            checks += 1
            if F._poly_of(c, P2, {}) == goal:
                return (t0, c), checks
    return None, checks


def learned_construct(task, model):
    """One forward pass, argmax per slot over ready candidates, one symbolic check."""
    import numpy as np
    with torch.no_grad():
        W = model._wvec(task).numpy()
    P = {k: F.pvar(i) for i, k in enumerate(F.INPUTS)}
    c0 = [c for c in F.generate(set(F.INPUTS), "t0", []) if c[0] != "abstain"]
    X0 = np.array([F.enc_action(c, model.names) for c in c0])
    t0 = c0[int(np.argmax(X0 @ W[0]))]
    P2 = dict(P, t0=F._poly_of(t0, P, {}))
    c1 = [c for c in F.generate(set(F.SRCS), "out", []) if c[0] != "abstain"]
    X1 = np.array([F.enc_action(c, model.names) for c in c1])
    out = c1[int(np.argmax(X1 @ W[1]))]
    return F._poly_of(out, P2, {}) == task.goal_poly()


def econ(tasks, model, reps=3):
    """Mean wall seconds per task: enumeration alone vs learned single-shot episode
    with verified fallback to enumeration. Best of `reps` timings per arm."""
    def t_enum():
        t = time.perf_counter()
        for x in tasks:
            enumerate_first(x)
        return time.perf_counter() - t

    def t_learned():
        t = time.perf_counter(); fb = 0
        for x in tasks:
            if not learned_construct(x, model):
                fb += 1
                enumerate_first(x)
        return time.perf_counter() - t, fb

    te = min(t_enum() for _ in range(reps))
    tl = [t_learned() for _ in range(reps)]
    best = min(tl)
    return {"enum_s_per_task": te / len(tasks), "learned_s_per_task": best[0] / len(tasks),
            "fallbacks": best[1], "speedup": te / best[0]}
