"""Rev15 analysis functions (uca-tests/unified-computational-architecture-rev15.md, §12, §15).

Every gate or replication decision is computed by these functions from rows; each is unit-tested against
fixtures with known outcomes, including one that must fail (tests/test_analysis15.py).
"""
from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as Fn


# -- statistics (§12) -------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def seed_reliability(vals, thr):
    k = sum(v >= thr for v in vals)
    return k / len(vals), wilson(k, len(vals))


def passes_threshold(vals, x, rel=0.9):
    """§10: '>= x' means mean >= x AND seed reliability >= rel at x."""
    return (sum(vals) / len(vals) >= x) and (seed_reliability(vals, x)[0] >= rel)


def bootstrap_ci(diffs, level=0.95, B=10000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    lo = means[int((1 - level) / 2 * B)]
    hi = means[min(B - 1, int((1 + level) / 2 * B))]
    return lo, hi


def paired_ci(a, b, **kw):
    """CI of the mean paired difference a - b (pairs by seed)."""
    assert len(a) == len(b)
    return bootstrap_ci([x - y for x, y in zip(a, b)], **kw)


def tost(a, b, margin, alpha=0.05, **kw):
    """Equivalence within +-margin: the (1 - 2 alpha) CI of the paired difference lies inside the margin."""
    lo, hi = paired_ci(a, b, level=1 - 2 * alpha, **kw)
    return (-margin < lo) and (hi < margin), (lo, hi)


def advantage(a, b, delta, **kw):
    """H3e-style: CI lower bound of (a - b) > 0 and mean difference >= delta."""
    lo, hi = paired_ci(a, b, **kw)
    d = sum(x - y for x, y in zip(a, b)) / len(a)
    return (lo > 0) and (d >= delta), (lo, hi, d)


def noninferior(a, b, margin, alpha=0.05, **kw):
    """One-sided non-inferiority: the lower (1 - alpha) bound of mean(a - b) is above -margin."""
    lo, _ = paired_ci(a, b, level=1 - 2 * alpha, **kw)    # the lower end of a two-sided 1-2a CI = one-sided 1-a bound
    return lo > -margin, lo


def h3e_verdict(gx, best, delta, **kw):
    adv, _ = advantage(gx, best, delta, **kw)
    if adv:
        return "advantage"
    eq, _ = tost(gx, best, delta, **kw)
    return "equivalence" if eq else "inconclusive"


def replicates(new_vals, ref, tol=0.05):
    """§16 Stage 1b.0: a finding replicates if the new mean is within tol of the reference value."""
    return abs(sum(new_vals) / len(new_vals) - ref) <= tol


def floor_claim(vals, floor, margin, **kw):
    """§12: 'at or below floor' needs the upper 95% bound <= floor + margin."""
    lo, hi = bootstrap_ci(list(vals), **kw)
    return hi <= floor + margin


def capacity_score(pc):
    """§10.1 H3e: mean pair-correct over the grid; pc maps (N, P) -> pair-correct, N in {8, 16}, P in {2, 4, 6, 8}."""
    keys = [(n, p) for n in (8, 16) for p in (2, 4, 6, 8)]
    missing = [k for k in keys if k not in pc]
    assert not missing, f"capacity grid incomplete: {missing}"
    return sum(pc[k] for k in keys) / len(keys)


# -- monitoring (§5.6) ------------------------------------------------------------------------------
def jacobian_radius(m, tok: int, z=None) -> float:
    """Spectral radius of the real-coordinate one-input-step Jacobian of a Fabric15 (write held fixed)."""
    N = m.N
    beta = Fn.softplus(m.beta_raw).detach()
    Cr, Ci = m.C_re.detach(), m.C_im.detach()
    ure, uim = m.B_re[tok].detach()[None], m.B_im[tok].detach()[None]
    z0 = torch.zeros(2 * N) if z is None else z.detach()

    def f(v):
        re, im = v[:N][None], v[N:][None]
        for _ in range(m.K):
            re, im = m.substep(re, im, ure, uim, beta, Cr, Ci)
        return torch.cat([re[0], im[0]])
    J = torch.autograd.functional.jacobian(f, z0)
    return float(torch.linalg.eigvals(J).abs().max())


def multistep_singular(m, x, start=0, h=None):
    """§5.6: singular values of the h-step Jacobian J_{t:t+h} = d z_{t+h} / d z_t along input sequence x
    (LongTensor[T]), using the actual writes of the trajectory (writes do not depend on z). Returns (max, min)."""
    N = m.N
    x = x.view(1, -1)
    h = x.shape[1] - start - 1 if h is None else h
    m.record = True
    with torch.no_grad():
        re, im = m.rollout(x[:, :start + 1])
        m.rollout(x[:, :start + h + 1])
    ws = m.trace["w"][start + 1:start + h + 1]
    m.record = False
    beta = Fn.softplus(m.beta_raw).detach()
    Cr, Ci = m.C_re.detach(), m.C_im.detach()

    def f(v):
        zr, zi = v[:N][None], v[N:][None]
        for ure, uim in ws:
            for _ in range(m.K):
                zr, zi = m.substep(zr, zi, ure, uim, beta, Cr, Ci)
        return torch.cat([zr[0], zi[0]])
    J = torch.autograd.functional.jacobian(f, torch.cat([re[0], im[0]]).detach())
    sv = torch.linalg.svdvals(J.double())
    return float(sv.max()), float(sv.min())


def neutral_init(m, vocab, n_traj=10, length=5, lo=0.95, hi=1.05, seed=0) -> tuple[bool, list[float]]:
    """§5.6 neutral-init check at z = 0 and on short random-input trajectories."""
    g = torch.Generator().manual_seed(seed)
    rads = [jacobian_radius(m, 0)]
    with torch.no_grad():
        for _ in range(n_traj):
            x = torch.randint(0, vocab, (1, length), generator=g)
            re, im = m.rollout(x)
            rads.append(jacobian_radius(m, int(x[0, -1]), torch.cat([re[0], im[0]])))
    return all(lo <= r <= hi for r in rads), rads


# -- resources (§15) --------------------------------------------------------------------------------
def proxy_flops_step(N, K=2, E=None, gate="state", O=8, query_step=False, feat=8, act=False):
    """Forward proxy FLOPs per input step for GX (§15 table). E = active coupling edges (dense: N^2).
    Transcendentals (sin, cos, sqrt, sigmoid) count 1 FLOP each; gathers and concatenations count 0."""
    E = N * N if E is None else E
    f = 20 * N + 6 * N                                  # context register, gate, frame + write
    f += 2 * N + N + 1                                  # context: cos/sin of phi, frame sqrt, gate sigmoid
    f += 10 * N + {"token": 0, "state": 8 * N, "rel": 6 * N}[gate]
    f += 2 * N + 1                                      # query: cos/sin of phi, gate sigmoid
    if act:
        f += 2 * N + 6 * N                              # cos/sin of psi + one complex multiply
    f += 2 * N                                          # rotation cos/sin (once per input step)
    f += K * (6 * N + 7 * N + 8 * E + 8 * N)
    if query_step:
        f += 3 * N + 6 * N + 6 * N                      # query normalization (sqrt, 2 div) + 2 complex multiplies
        f += 2 * feat * N * O
    return f


def coupling_share(N, K=2, gate="state"):
    return K * 8 * N * N / proxy_flops_step(N, K=K, gate=gate)
