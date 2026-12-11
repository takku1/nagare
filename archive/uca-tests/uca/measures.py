"""Section 4 + 15 (exact measure conversion): finite exact measures and a
compact affine-modular representation. Every function reports an operation
count so experiments can compare cost deterministically."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd
from typing import Callable, Hashable


class Ops:
    """Deterministic operation counter (the primary cost unit)."""

    def __init__(self):
        self.n = 0

    def __call__(self, k: int = 1):
        self.n += k


@dataclass
class FiniteMeasure:
    w: dict  # outcome -> Fraction (nonnegative); probability if it sums to 1

    def mass(self) -> Fraction:
        return sum(self.w.values(), Fraction(0))

    def pushforward(self, F: Callable[[Hashable], Hashable], ops: Ops | None = None):
        out: dict = {}
        for x, p in self.w.items():
            y = F(x)
            out[y] = out.get(y, Fraction(0)) + p
            if ops:
                ops()
        return FiniteMeasure(out)

    def kernel(self, K: Callable[[Hashable], dict]):
        """Stochastic transport by a declared Markov kernel K(x) -> {y: p}."""
        out: dict = {}
        for x, p in self.w.items():
            row = K(x)
            if sum(row.values(), Fraction(0)) != 1:
                raise ValueError("kernel row must be a probability")
            for y, q in row.items():
                out[y] = out.get(y, Fraction(0)) + p * q
        return FiniteMeasure(out)

    def reweight(self, g: Callable[[Hashable], Fraction]):
        """R_g(mu) = g mu / int g dmu. Requires g >= 0 and positive finite normalizer."""
        vals = {x: g(x) for x in self.w}
        if any(v < 0 for v in vals.values()):
            raise ValueError("negative weight")
        Z = sum((vals[x] * p for x, p in self.w.items()), Fraction(0))
        if Z <= 0:
            raise ZeroDivisionError("nonpositive normalizer")
        return FiniteMeasure({x: vals[x] * p / Z for x, p in self.w.items()})

    def prob(self, pred) -> Fraction:
        return sum((p for x, p in self.w.items() if pred(x)), Fraction(0))


def tv(mu: FiniteMeasure, nu: FiniteMeasure) -> Fraction:
    keys = set(mu.w) | set(nu.w)
    return sum((abs(mu.w.get(k, 0) - nu.w.get(k, 0)) for k in keys), Fraction(0)) / 2


def uniform(N: int) -> FiniteMeasure:
    return FiniteMeasure({x: Fraction(1, N) for x in range(N)})


# --------------------------------------------------------------------------
# Compact representation: X ~ Uniform{0..N-1}; query P((a X + c) mod M == y)
# --------------------------------------------------------------------------
def _egcd(a, b, ops: Ops):
    x0, x1, y0, y1 = 1, 0, 0, 1
    while b:
        ops()
        q, a, b = a // b, b, a % b
        x0, x1 = x1, x0 - q * x1
        y0, y1 = y1, y0 - q * y1
    return a, x0, y0


@dataclass(frozen=True)
class UniformInterval:
    N: int

    def affine_mod_query(self, a: int, c: int, M: int, y: int, ops: Ops | None = None):
        """Exact P((aX+c) mod M = y) in O(log M) ops, valid for every N >= 1.

        Reduction: a x == y - c (mod M). With g = gcd(a, M) solvable iff g | (y-c);
        then x == x0 (mod M/g) and we count residues in [0, N).
        Returns (probability, certificate) where the certificate is the reduced
        congruence so a verifier can recheck it independently.
        """
        ops = ops or Ops()
        g, s, _ = _egcd(a % M, M, ops)
        rhs = (y - c) % M
        if rhs % g:
            return Fraction(0), {"solvable": False, "g": g}
        Mp = M // g
        x0 = (s * (rhs // g)) % Mp
        ops(4)
        cnt = 0 if x0 >= self.N else (self.N - 1 - x0) // Mp + 1
        return Fraction(cnt, self.N), {"solvable": True, "x0": x0, "mod": Mp, "count": cnt}


def enumerate_query(N, a, c, M, y, ops: Ops | None = None) -> Fraction:
    """Baseline: materialise and scan all N states."""
    ops = ops or Ops()
    hit = 0
    for x in range(N):
        ops()
        hit += ((a * x + c) % M) == y
    return Fraction(hit, N)


def verify_congruence_cert(N, a, c, M, y, prob: Fraction, cert, ops: Ops | None = None) -> bool:
    """Independent verifier: rechecks the reduced congruence on the residue
    classes mod M (O(M) work, independent of N) rather than trusting the solver."""
    ops = ops or Ops()
    if not cert["solvable"]:
        for r in range(M):
            ops()
            if (a * r + c) % M == y:
                return False
        return prob == 0
    Mp = cert["mod"]
    # every residue r in [0, M) satisfies the query iff r == x0 (mod Mp)
    for r in range(M):
        ops()
        if (((a * r + c) % M) == y) != ((r - cert["x0"]) % Mp == 0):
            return False
    # recount independently by full periods over M
    q, rem = divmod(N, M)
    hits_per_period = sum(1 for r in range(M) if (a * r + c) % M == y)
    tail = sum(1 for r in range(rem) if (a * r + c) % M == y)
    ops(M + rem)
    return Fraction(q * hits_per_period + tail, N) == prob
