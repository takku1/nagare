"""Sections 6, 9, 10, 15: error certificates, composition, decision intervals,
cluster radii, linear-solve bounds and certificate-reuse break-even."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import numpy as np


class Verdict:
    VALID = "valid"
    INVALID = "invalid"
    UNKNOWN = "unknown"


# ---- scalar Lipschitz composition (Section 6 / 9) -------------------------
@dataclass(frozen=True)
class ErrorRule:
    """E' <= L * E + eps for one operation in one scalar error domain."""
    domain: str
    L: float
    eps: float

    def __call__(self, E: float) -> float:
        return self.L * E + self.eps


class Registry:
    """Supported error-domain transitions (Section 9). Missing -> unknown."""

    def __init__(self):
        self.rules: dict[tuple[str, str], ErrorRule] = {}

    def add(self, op: str, rule: ErrorRule):
        self.rules[(op, rule.domain)] = rule

    def compose(self, ops: list[str], domain: str, E0: float = 0.0):
        E = E0
        for op in ops:
            r = self.rules.get((op, domain))
            if r is None:
                return Verdict.UNKNOWN, None
            E = r(E)
        return Verdict.VALID, E


# ---- decision threshold (Section 9 table) --------------------------------
def decide_strict_gt(lo, hi, t):
    """Certify c^T x > t from an interval [lo, hi]."""
    if lo > hi:
        raise ValueError("empty interval")
    if lo > t:
        return True
    if hi <= t:
        return False
    return None  # refine or abstain


# ---- cluster radii (Section 9) -------------------------------------------
def merge_radius(eA, zA, eB, zB, z, d: Callable):
    return max(eA + d(zA, z), eB + d(zB, z))


# ---- matvec and linear solve (Sections 9, 15) ----------------------------
def matvec_bound(A, Ah, x, xh):
    """||Ax - Ah xh|| <= ||A - Ah|| ||x|| + ||Ah|| ||x - xh||  (2-norms)."""
    return (np.linalg.norm(A - Ah, 2) * np.linalg.norm(x)
            + np.linalg.norm(Ah, 2) * np.linalg.norm(x - xh))


def solve_bound(r, eA, xh_norm, m):
    """||x - xh|| <= (r + eA ||xh||) / m with certified 0 < m <= lambda_min(A)."""
    if not m > 0:
        raise ValueError("inverse bound m must be certified positive")
    return (r + eA * xh_norm) / m


@dataclass
class ChainResult:
    status: str  # Exact | Abstained
    decision: bool | None
    e_x: float
    interval: tuple[float, float]
    steps: int = 0
    rho: float | None = None  # rev5 R3 contraction certificate of the refinement op


def certified_decision_chain(A, b, k, delta, c, t, safety=1e-9, refine: int = 0):
    """End-to-end example of Section 15 in floating point with conservative
    rounding padding. Returns a decision only when the certified interval
    clears the threshold; otherwise abstains.

    - A symmetric PD; approximation Ah = delta*I + top-k of (A - delta I).
    - eA = ||A - Ah||_2 (computed, padded); m = lambda_min(Ah) - eA (Weyl).
    """
    n = A.shape[0]
    R = A - delta * np.eye(n)
    w, U = np.linalg.eigh(R)
    idx = np.argsort(w)[::-1][:k]
    Ah = delta * np.eye(n) + (U[:, idx] * w[idx]) @ U[:, idx].T
    eA = np.linalg.norm(A - Ah, 2) * (1 + 1e-12) + safety
    m = np.linalg.eigvalsh(Ah).min() - eA - safety  # Weyl lower bound on lambda_min(A)
    xh = np.linalg.solve(Ah, b)
    r = np.linalg.norm(b - Ah @ xh) * (1 + 1e-12) + safety
    if m <= 0:
        return ChainResult("Abstained", None, float("inf"), (-np.inf, np.inf))
    e_x = solve_bound(r, eA, np.linalg.norm(xh), m)
    mid = float(c @ xh)
    rad = float(np.linalg.norm(c) * e_x) + safety
    lo, hi = mid - rad, mid + rad
    d = decide_strict_gt(lo, hi, t)
    steps = 0
    lam_h = np.linalg.eigvalsh(Ah).min()
    rho = eA / lam_h  # rev5 R3: refinement admissible only with rho < 1
    if rho >= 1:
        refine = 0
    while d is None and steps < int(refine):
        # Refinement: preconditioned iterative refinement with Ah as the
        # preconditioner. Each step costs one dense matvec plus one cheap Ah solve
        # and contracts the error by at most eA / lambda_min(Ah) < 1.
        steps += 1
        xh = xh + np.linalg.solve(Ah, b - A @ xh)
        r_true = np.linalg.norm(b - A @ xh) * (1 + 1e-12) + safety
        e_x = solve_bound(r_true, 0.0, 0.0, m)  # ||x-xh|| <= ||b-A xh|| / lambda_min(A)
        mid = float(c @ xh)
        rad = float(np.linalg.norm(c) * e_x) + safety
        lo, hi = mid - rad, mid + rad
        d = decide_strict_gt(lo, hi, t)
    return ChainResult("Exact" if d is not None else "Abstained", d, e_x, (lo, hi), steps, float(rho))


def section15_rational_example():
    """The worked example in exact rational arithmetic where possible."""
    A = [Fraction(5), Fraction(2), Fraction(11, 10)]
    Ah = [Fraction(5), Fraction(2), Fraction(1)]
    b = [Fraction(5), Fraction(2), Fraction(1)]
    xh = [Fraction(1)] * 3
    m = Fraction(1)
    eA = max(abs(a - h) for a, h in zip(A, Ah))  # diagonal => operator norm
    r2 = sum((bi - hi * xi) ** 2 for bi, hi, xi in zip(b, Ah, xh))
    assert r2 == 0
    # e_x = (0 + eA*sqrt(3))/m ; compare squared to stay rational
    e_x_sq = (eA ** 2) * 3 / m ** 2
    x_true = [bi / ai for bi, ai in zip(b, A)]
    err_sq = sum((xt - xi) ** 2 for xt, xi in zip(x_true, xh))
    t = Fraction(7, 10)
    # interval lower endpoint 1 - e_x > 0.7  <=>  e_x < 0.3  <=>  e_x^2 < 0.09
    return {"eA": eA, "e_x_sq": e_x_sq, "true_err_sq": err_sq,
            "bound_holds": err_sq <= e_x_sq, "decision_certified": e_x_sq < (1 - t) ** 2,
            "true_value": x_true[2], "true_decision": x_true[2] > t}


# ---- reweighting TV constant (rev5 R2) -------------------------------------
def reweight_tv_constant(mu_w: dict, g: dict, tight=True):
    """rev5: ||R_g mu - R_g nu||_TV <= gmax / mu(g) * ||mu - nu||_TV <= gmax/gmin * TV."""
    gmax, gmin = max(g.values()), min(g.values())
    if not tight:
        return gmax / gmin
    return gmax / sum(g[x] * p for x, p in mu_w.items())


# ---- certificate reuse economics (Section 10) ----------------------------
def reuse_pays(C_proof, C_maint, fresh: list[float], applic: list[float]) -> bool:
    return sum(f - a for f, a in zip(fresh, applic)) > C_proof + C_maint


def reuse_break_even_N(C_proof, C_maint, C_fresh, C_applic):
    """Smallest N with N(C_fresh - C_applic) > C_proof + C_maint, or None."""
    gain = C_fresh - C_applic
    if gain <= 0:
        return None
    import math
    return math.floor((C_proof + C_maint) / gain) + 1


# ---- Section 16.4 partition ----------------------------------------------
def break_even(prod_D, over_D, prod_E, over_E) -> bool:
    return prod_D - prod_E > over_E - over_D
