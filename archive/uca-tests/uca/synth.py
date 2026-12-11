"""R8b: forward, backward, factorizing and bidirectional construction (rev8 §51-52).

Targets are exact integer polynomials over in0..in3. A construction is an
expression tree over the inputs with add/sub/mul. Every arm shares the same
exact core; arms differ only in which candidates they generate and in what
order they try them. Every accepted construction is re-verified independently.
"""
from __future__ import annotations

import itertools
import math
import random
import time
from functools import lru_cache

import numpy as np
import sympy as sp

INPUTS = ["in0", "in1", "in2", "in3"]
NV = len(INPUTS)
OPS = ["add", "sub", "mul"]
SYMS = sp.symbols(" ".join(INPUTS))


# ---- exact polynomials -----------------------------------------------------------
def var(i):
    e = [0] * NV; e[i] = 1
    return {tuple(e): 1}


def padd(p, q, s=1):
    r = dict(p)
    for k, v in q.items():
        r[k] = r.get(k, 0) + s * v
        if r[k] == 0:
            del r[k]
    return r


def pmul(p, q):
    r = {}
    for (a, x), (b, y) in itertools.product(p.items(), q.items()):
        k = tuple(i + j for i, j in zip(a, b))
        r[k] = r.get(k, 0) + x * y
        if r[k] == 0:
            del r[k]
    return r


def key(p):
    return tuple(sorted(p.items()))


def apply(op, p, q):
    return padd(p, q) if op == "add" else padd(p, q, -1) if op == "sub" else pmul(p, q)


def deg(p):
    return max((sum(m) for m in p), default=0)


def to_sympy(p):
    return sp.Poly(sum(c * sp.prod([s ** e for s, e in zip(SYMS, m)]) for m, c in p.items()) if p else 0, *SYMS)


def from_sympy(P):
    return {tuple(m): int(c) for m, c in P.terms() if c != 0}


def divides(A, G):
    """Exact quotient G / A or None (cheap prefilters, then sympy division)."""
    if not A or not G:
        return None
    if any(all(ma[i] == 0 for ma in A) is False and all(mg[i] == 0 for mg in G) for i in range(NV)):
        return None
    if deg(A) > deg(G):
        return None
    if len(A) == 1:                                   # monomial divisor: exact and fast
        (ma, ca), = A.items()
        out = {}
        for mg, cg in G.items():
            e = tuple(x - y for x, y in zip(mg, ma))
            if min(e) < 0 or cg % ca:
                return None
            out[e] = cg // ca
        return out
    q, r = sp.div(to_sympy(G), to_sympy(A))
    if not r.is_zero or any(not c.is_integer for c in q.coeffs()):
        return None
    return from_sympy(q)


# ---- expressions ---------------------------------------------------------------------
P_IN = {x: var(i) for i, x in enumerate(INPUTS)}


def poly_of(e):
    if isinstance(e, str):
        return P_IN[e]
    return apply(e[0], poly_of(e[1]), poly_of(e[2]))


def n_ops(e):
    return 0 if isinstance(e, str) else 1 + n_ops(e[1]) + n_ops(e[2])


def evaluate(e, env):
    if isinstance(e, str):
        return env[e]
    a, b = evaluate(e[1], env), evaluate(e[2], env)
    return a + b if e[0] == "add" else a - b if e[0] == "sub" else a * b


def numeric_check(e, G, rng, bound=10**6, points=5):
    """Evaluate e and G at random integer points with exact Python integers (rev10 Section 4).
    numpy is deliberately not used: it coerces values in [2**63, 2**64) to uint64/float (R8b-INT)."""
    for _ in range(points):
        env = {x: rng.randint(-bound, bound) for x in INPUTS}
        gv = sum(c * math.prod(env[x] ** k for x, k in zip(INPUTS, m)) for m, c in G.items())
        if evaluate(e, env) != gv:
            return False
    return True


def verify(e, G, rng, bound=10**6, points=5):
    """Independent check: exact polynomial identity AND exact numeric agreement at random points."""
    return e is not None and poly_of(e) == G and numeric_check(e, G, rng, bound, points)


# ---- forward table (observational-equivalence enumeration) ------------------------------
@lru_cache(maxsize=None)
def forward_levels(max_size):
    """levels[k] = {key: (expr, poly)} for expressions with exactly k ops (first found)."""
    seen = {}
    levels = [{}]
    for x in INPUTS:
        k = key(P_IN[x]); seen[k] = x; levels[0][k] = (x, P_IN[x])
    for size in range(1, max_size + 1):
        lv = {}
        for i in range(size):
            j = size - 1 - i
            for (el, pl), (er, pr) in itertools.product(levels[i].values(), levels[j].values()):
                for op in OPS:
                    p = apply(op, pl, pr); k = key(p)
                    if k not in seen:
                        seen[k] = (op, el, er); lv[k] = ((op, el, er), p)
        levels.append(lv)
    return levels


def forward_search(G, cap):
    """Arm A: per-task bottom-up enumeration, charged per generated polynomial."""
    target = key(G); checks = 0
    seen = {}; levels = [{}]
    for x in INPUTS:
        k = key(P_IN[x]); seen[k] = x; levels[0][k] = (x, P_IN[x]); checks += 1
        if k == target:
            return x, checks
    size = 0
    while checks < cap:
        size += 1; lv = {}
        for i in range(size):
            for (el, pl), (er, pr) in itertools.product(levels[i].values(), levels[size - 1 - i].values()):
                for op in OPS:
                    checks += 1
                    p = apply(op, pl, pr); k = key(p)
                    if k == target:
                        return (op, el, er), checks
                    if k not in seen:
                        seen[k] = 1; lv[k] = ((op, el, er), p)
                    if checks >= cap:
                        return None, checks
        levels.append(lv)
    return None, checks


# ---- backward construction --------------------------------------------------------------
class Cap(Exception):
    pass


class Constructor:
    """mode: 'B' backward (input outer operands), 'C' B + factorization,
    'D' bidirectional (forward table join, outer operands = forward objects of size <= 1).
    order: None (generation order) | 'heuristic' | a callable scoring candidates.
    bound: rev11 phase 11.1. If True, a goal whose degree needs more tree depth than remains is
    pruned (uca.bounds.depth; layer-B tested). Off by default, so every earlier result is unchanged."""

    def __init__(self, mode, order=None, cap=20000, fwd_size=2, trace=False, bound=False):
        self.mode, self.order, self.cap, self.bound = mode, order, cap, bound
        self.trace_on = trace; self.trace = []
        lv = forward_levels(fwd_size if mode == "D" else 1)
        if mode == "D":
            self.fwd = {k: e for L in lv for k, (e, _) in L.items()}
            self.outer = [(e, p) for L in lv[:2] for (e, p) in L.values()]
        else:
            self.fwd = {k: e for L in lv[:2] for k, (e, _) in L.items()}     # inputs + primitives
            self.outer = [(x, P_IN[x]) for x in INPUTS]
        # leaves of a returned tree are fwd objects; outer operands are among them
        self.m_leaf = max(deg(dict(k)) for k in self.fwd)
        self.bound_evals = self.pruned = 0

    def run(self, G, depth):
        """Iterative deepening (shortest constructions first) with a path cycle
        check: a residual equal to an ancestor goal is never expanded (sound)."""
        self.checks = 0; self.fail = set(); self.trace = []; self.bound_evals = self.pruned = 0
        try:
            for dd in range(1, depth + 1):
                e = self._solve(G, dd, frozenset())
                if e is not None:
                    return e, self.checks
        except Cap:
            pass
        return None, self.checks

    def _tick(self):
        self.checks += 1
        if self.checks > self.cap:
            raise Cap

    def candidates(self, G):
        out = []
        for (ea, A) in self.outer:
            for op, pos in (("add", 0), ("sub", 0), ("sub", 1), ("mul", 0)):
                if op == "mul":
                    R = divides(A, G)
                else:
                    R = padd(G, A, -1) if op == "add" else padd(G, A, +1) if pos == 0 else padd(A, G, -1)
                if R is None or key(R) == key(G):
                    continue
                out.append(("inv", op, pos, ea, A, R))
        if self.mode == "C" and deg(G) >= 2 and len(G) > 1:
            try:
                c, facs = sp.factor_list(to_sympy(G))
            except Exception:
                facs, c = [], 1
            flat = [from_sympy(f) for f, m in facs for _ in range(m)]
            seenA = set()
            for r in range(1, len(flat)):
                for idx in itertools.combinations(range(len(flat)), r):
                    A = {tuple([0] * NV): 1}
                    for i in idx:
                        A = pmul(A, flat[i])
                    B = {tuple([0] * NV): int(c)}
                    for i in range(len(flat)):
                        if i not in idx:
                            B = pmul(B, flat[i])
                    if key(A) in seenA:
                        continue
                    seenA.add(key(A))
                    out.append(("fact", "mul", 0, None, A, B))
        return out

    def _rank(self, G, cands):
        if self.order is None:
            return cands
        if self.order == "heuristic":
            def h(c):
                both = key(c[5]) in self.fwd and (c[0] == "inv" or key(c[4]) in self.fwd)
                return (0 if both else 1, len(c[5]) + (len(c[4]) if c[0] == "fact" else 0))
            return sorted(cands, key=h)
        s = self.order(G, cands, self.fwd)
        return [cands[i] for i in np.argsort(-s, kind="stable")]

    def _solve(self, G, d, path):
        self._tick()
        k = key(G)
        if k in self.fwd:
            return self.fwd[k]
        if d <= 0 or (k, d) in self.fail:
            return None
        if self.bound:
            from uca.bounds import depth as _depth
            self.bound_evals += 1
            if _depth(deg(G), self.m_leaf) > d:
                self.pruned += 1
                self.fail.add((k, d))
                return None
        path = path | {k}
        ranked = self._rank(G, self.candidates(G))
        if self.trace_on:   # non-interference channels 1 and 3: expansion order and candidate metadata
            self.trace.append((k, d, tuple((c[0], c[1], c[2], key(c[5])) for c in ranked)))
        for c in ranked:
            kind, op, pos, ea, A, R = c
            if key(R) in path or (kind == "fact" and key(A) in path):
                continue
            self._tick()
            if kind == "inv":
                sub = self._solve(R, d - 1, path)
                if sub is not None:
                    return (op, sub, ea) if pos == 0 else (op, ea, sub)
            else:
                sa = self._solve(A, d - 1, path)
                if sa is not None:
                    sb = self._solve(R, d - 1, path)
                    if sb is not None:
                        return ("mul", sa, sb)
        self.fail.add((k, d))
        return None


# ---- learned ordering (logistic regression over generic structural features) ------------
def feats(G, c, fwd):
    kind, op, pos, ea, A, R = c
    oh = [kind == "fact", op == "add", op == "sub" and pos == 0, op == "sub" and pos == 1, op == "mul" and kind == "inv"]
    nvars = lambda p: sum(any(m[i] for m in p) for i in range(NV))
    mx = lambda p: max((abs(v) for v in p.values()), default=0)
    return np.array(oh + [len(G), deg(G), len(A), deg(A), len(R), deg(R), key(R) in fwd,
                          kind == "fact" and key(A) in fwd, len(R) / max(1, len(G)), np.log1p(mx(R)), nvars(R),
                          deg(R) < deg(G), 1.0], dtype=float)


class Ranker:
    def __init__(self, w=None):
        self.w = w

    def __call__(self, G, cands, fwd):
        X = np.stack([feats(G, c, fwd) for c in cands])
        return X @ self.w

    @staticmethod
    def train(examples, epochs=300, lr=0.1, l2=1e-3):
        X = np.stack([x for x, _ in examples]); y = np.array([t for _, t in examples], float)
        mu, sd = X.mean(0), X.std(0) + 1e-9; sd[-1] = 1; mu[-1] = 0
        Z = (X - mu) / sd
        w = np.zeros(X.shape[1])
        for _ in range(epochs):
            p = 1 / (1 + np.exp(-(Z @ w)))
            w -= lr * (Z.T @ (p - y) / len(y) + l2 * w)
        # fold normalization into weights for fast inference
        wf = w / sd; wf[-1] = w[-1] - (mu / sd) @ w
        return Ranker(wf)


def collect_examples(mode, targets, depth_of, sub_cap=3000):
    """Offline: at each node on a solution path, label every candidate by whether
    its obligations are solvable (within sub_cap). Returns (examples, charged)."""
    ex, charged = [], 0
    base = Constructor(mode, cap=sub_cap)
    for G, d in ((g, depth_of(g)) for g in targets):
        stack = [(G, d)]
        while stack:
            g, dd = stack.pop()
            if key(g) in base.fwd or dd <= 0:
                continue
            path_next = None
            for c in base.candidates(g):
                kind, op, pos, ea, A, R = c
                e1, c1 = base.run(R, dd - 1); charged += c1
                ok = e1 is not None
                if ok and kind == "fact":
                    e2, c2 = base.run(A, dd - 1); charged += c2; ok = e2 is not None
                ex.append((feats(g, c, base.fwd), ok))
                if ok and path_next is None:
                    path_next = (R, dd - 1)
            if path_next:
                stack.append(path_next)
    return ex, charged


# ---- benchmark ---------------------------------------------------------------------------
def gen(topology, r, depth=None, ops=None):
    leaf = lambda: r.choice(INPUTS)
    op = lambda: r.choice(OPS)
    if topology == "chain":
        e = (op(), leaf(), leaf())
        for _ in range(depth - 1):
            e = (op(), e, leaf()) if r.random() < 0.5 else (op(), leaf(), e)
        return e
    if topology == "balanced":
        def b(d):
            return leaf() if d == 0 else (op(), b(d - 1), b(d - 1))
        return b(depth)
    if topology == "irregular":
        def t(n):
            if n == 0:
                return leaf()
            k = r.randint(0, n - 1)
            return (op(), t(k), t(n - 1 - k))
        return t(ops)
    if topology == "shared":
        A = (op(), leaf(), leaf()) if r.random() < 0.5 else (op(), (op(), leaf(), leaf()), leaf())
        form = r.randint(0, 2)
        if form == 0:
            return (op(), A, A)
        if form == 1:
            return (op(), A, (op(), A, leaf()))
        return (op(), (op(), A, leaf()), A)
    raise ValueError(topology)


def suite(seed, n=100):
    r = random.Random(seed)
    out = []
    for d in (2, 3, 4, 5):
        out += [("chain", d, gen("chain", r, depth=d)) for _ in range(n // 4)]
    for d in (2, 3):
        out += [(f"balanced{d}", d, gen("balanced", r, depth=d)) for _ in range(n // 2)]
    out += [("irregular", None, gen("irregular", r, ops=r.randint(3, 6))) for _ in range(n)]
    out += [("shared", None, gen("shared", r)) for _ in range(n)]
    return out


def timed(fn):
    t = time.perf_counter(); v = fn(); return v, time.perf_counter() - t
