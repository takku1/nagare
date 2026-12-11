"""Exhaustive reference solver: rev10 Section 12, phase 10.2.

Cost model, matching ``synth.n_ops``: an expression is a binary tree over inputs in0..in3 with
operations add, sub and mul, no constants and no sharing. Its cost is the number of operations.
V*(G) is the least cost of any expression whose polynomial equals G exactly.

Method:
* ``table_ops`` levels are enumerated bottom-up, keeping one minimal witness per polynomial. Dedup
  is exact for tree cost: any subtree computing p can be swapped for a minimal witness of p without
  increasing the total.
* ``le(G, k)`` answers "is V*(G) <= k?" beyond the table by an exact split query. The root's smaller
  child has cost at most (k-1)//2. It is enumerated from the table, and the partner it forces
  (G-p, p-G, G+p, G/p) is checked recursively.

Independence (rev10 Section 4): this module shares nothing with ``synth.py`` except the expression
type, nested tuples (op, left, right) with leaves named "in0".."in3". Polynomial arithmetic, exact
division and enumeration are reimplemented here, so the two can be differentially tested (layer V).
"""
from __future__ import annotations

NAMES = ("in0", "in1", "in2", "in3")
OPS = ("add", "sub", "mul")
NV = len(NAMES)


# ---- canonical integer polynomials: sorted tuple of (exponent tuple, nonzero int) ---------------
def leaf(i: int):
    e = [0] * NV
    e[i] = 1
    return ((tuple(e), 1),)


def _canon(d: dict):
    return tuple(sorted((m, c) for m, c in d.items() if c))


def add(p, q, sign: int = 1):
    d = dict(p)
    for m, c in q:
        d[m] = d.get(m, 0) + sign * c
    return _canon(d)


def mul(p, q):
    d: dict = {}
    for m1, c1 in p:
        for m2, c2 in q:
            m = tuple(a + b for a, b in zip(m1, m2))
            d[m] = d.get(m, 0) + c1 * c2
    return _canon(d)


def apply(op: str, p, q):
    if op == "add":
        return add(p, q)
    if op == "sub":
        return add(p, q, -1)
    return mul(p, q)


def poly(e):
    """Polynomial of an expression tree."""
    if isinstance(e, str):
        return leaf(NAMES.index(e))
    return apply(e[0], poly(e[1]), poly(e[2]))


def cost(e) -> int:
    return 0 if isinstance(e, str) else 1 + cost(e[1]) + cost(e[2])


def _lead(p):
    """Leading term in lex order (largest exponent tuple)."""
    return max(p, key=lambda t: t[0])


def exact_div(g, p):
    """q with g == p*q over the integers, or None. Lex-order long division by a single divisor: if p
    divides g, the remainder is zero and every quotient coefficient is an integer."""
    if not p:
        return None
    if not g:
        return ()
    pm, pc = _lead(p)
    for v in range(NV):  # per-variable degree prefilter
        if max(m[v] for m, _ in p) > max(m[v] for m, _ in g):
            return None
    r = dict(g)
    q: dict = {}
    while r:
        rm = max(r)
        rc = r[rm]
        if any(a < b for a, b in zip(rm, pm)) or rc % pc:
            return None
        tm = tuple(a - b for a, b in zip(rm, pm))
        tc = rc // pc
        q[tm] = q.get(tm, 0) + tc
        for m, c in p:
            mm = tuple(a + b for a, b in zip(m, tm))
            r[mm] = r.get(mm, 0) - tc * c
            if r[mm] == 0:
                del r[mm]
    return _canon(q)


# ---- reference solver ----------------------------------------------------------------------------
class Reference:
    """``extra``: additional cost-0 leaves, for V* from an intermediate state whose available values
    M include them (rev11 S20). Their witnesses are the names "m0", "m1", ..., which ``poly`` does
    not evaluate; costs and polynomials stay exact."""

    def __init__(self, table_ops: int = 5, extra=()):
        self.K = table_ops
        self.size: dict = {}
        self.wit: dict = {}
        self.levels: list[list] = [[]]
        for i, x in enumerate(NAMES):
            p = leaf(i)
            self.size[p], self.wit[p] = 0, x
            self.levels[0].append(p)
        for i, p in enumerate(extra):
            if p not in self.size:
                self.size[p], self.wit[p] = 0, f"m{i}"
                self.levels[0].append(p)
        for k in range(1, table_ops + 1):
            lv = []
            for i in range(k):
                j = k - 1 - i
                for p in self.levels[i]:
                    for q in self.levels[j]:
                        for op in OPS:
                            r = apply(op, p, q)
                            if r not in self.size:
                                self.size[r] = k
                                self.wit[r] = (op, self.wit[p], self.wit[q])
                                lv.append(r)
            self.levels.append(lv)
        self._memo: dict = {}

    def le(self, g, k: int):
        """A witness expression of cost <= k for g, or None if V*(g) > k."""
        s = self.size.get(g)
        if s is not None:
            return self.wit[g] if s <= k else None
        if k <= self.K:
            return None  # the table is complete up to K
        if (g, k) in self._memo:
            return self._memo[(g, k)]
        found = None
        for i in range((k - 1) // 2 + 1):
            j = k - 1 - i
            for lvl in range(i + 1):
                for p in self.levels[lvl]:
                    wp = self.wit[p]
                    for q, make in ((add(g, p, -1), lambda wp, wq: ("add", wp, wq)),   # g = p + q
                                    (add(p, g, -1), lambda wp, wq: ("sub", wp, wq)),   # g = p - q
                                    (add(g, p), lambda wp, wq: ("sub", wq, wp))):      # g = q - p
                        wq = self.le(q, j)
                        if wq is not None:
                            found = make(wp, wq)
                            break
                    if found is None and p:
                        q = exact_div(g, p)
                        if q is not None:
                            wq = self.le(q, j)
                            if wq is not None:
                                found = ("mul", wp, wq)
                    if found is not None:
                        break
                if found is not None:
                    break
            if found is not None:
                break
        self._memo[(g, k)] = found
        return found

    def optimum(self, g, k_max: int = 7):
        """(V*(g), minimal witness), or (None, None) if V*(g) > k_max."""
        s = self.size.get(g)
        if s is not None:
            return s, self.wit[g]
        for k in range(self.K + 1, k_max + 1):
            w = self.le(g, k)
            if w is not None:
                return k, w
        return None, None


def straight_line_costs(max_ops: int, leaves=None) -> dict:
    """Least straight-line cost (operations, with sharing) of every polynomial reachable in
    <= max_ops steps from ``leaves`` (default: the inputs). Breadth-first over the sets of values
    computed so far, deduplicated by set. Exact, and exponential: keep max_ops <= 3."""
    base = tuple(leaf(i) for i in range(NV)) if leaves is None else tuple(leaves)
    best = {p: 0 for p in base}
    frontier = {frozenset()}
    for k in range(1, max_ops + 1):
        nxt = set()
        for st in frontier:
            vals = base + tuple(st)
            for p in vals:
                for q in vals:
                    for op in OPS:
                        r = apply(op, p, q)
                        if r not in best:
                            best[r] = k
                        if r not in base and r not in st:
                            nxt.add(st | {r})
        frontier = nxt
    return best


def from_synth(G):
    """Convert a synth polynomial dict to this module's canonical form (data only, no shared code)."""
    return _canon(dict(G))
