"""Numerical checks for the discrete Held Present design (docs/archive/2026-12-11-pre-core-nagare/Held-Present-Discrete-Design.md).

One experiment per proposition. Each prints its result and the result is collected in
results/heldpresent.json. Deterministic (fixed seeds). CPU, < 1 minute.

  E1  Prop 1 (LTI superposition): no linear time-invariant system + fixed linear readout holds content
      through same-set distractors at variable recall time. Families: uniform leak, heterogeneous leaks,
      random stable linear RNN, shift register. Best ridge readout, trained on the task itself.
  E1b Cor 1.1 (leaky units): entry + retention <= 1 for every leak rate (m <= k), checked on a grid.
  E2  Prop 2 (surprise-only gating): with a learned linear next-input predictor, the surprise of the
      cued item and of distractors has (near) identical distributions; best threshold gate vs the
      relevance gate on the cued-hold task.
  E3  Prop 3 (HPM sufficiency): unit-wise latch realization; persistence (exact), protection (autograd
      Jacobian exactly 0), releasability (gain), and task accuracy vs distractor count.
  E4  Prop 4 (composition needs holding): chain(k) with exact HOLD+UPDATE vs decaying hold + noise.
  E5  Prop 5 (monitor): slot choice blind to occupancy overwrites held content at the occupancy rate.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

torch.set_default_dtype(torch.float64)
OUT = Path(__file__).resolve().parents[2] / "results" / "heldpresent.json"
R: dict = {}


def codes(n, d, g):
    c = torch.randn(n, d, generator=g)
    return c / c.norm(dim=1, keepdim=True)


# ---------------------------------------------------------------- E1: LTI impossibility
def lti_task(n, V, d, Tmin, Tmax, p_dis, g):
    """content at t=0, then each step a distractor (same code set) with prob p_dis or a blank (zero);
    recall time T uniform in [Tmin, Tmax]. Returns inputs (n, Tmax+1, d), T, labels."""
    C = codes(V, d, torch.Generator().manual_seed(7))
    lab = torch.randint(0, V, (n,), generator=g)
    u = torch.zeros(n, Tmax + 1, d)
    u[:, 0] = C[lab]
    dis = torch.randint(0, V, (n, Tmax + 1), generator=g)
    on = torch.rand(n, Tmax + 1, generator=g) < p_dis
    u[:, 1:] = (C[dis] * on[..., None])[:, 1:]
    T = torch.randint(Tmin, Tmax + 1, (n,), generator=g)
    return u, T, lab, C


def lti_run(A, B, u, T):
    n, L, _ = u.shape
    x = torch.zeros(n, A.shape[0])
    out = torch.zeros(n, A.shape[0])
    for t in range(L):
        x = x @ A.T + u[:, t] @ B.T
        hit = T == t
        out[hit] = x[hit]
    return out


def ridge_eval(A, B, p_dis, g, V=8, d=16, Tmin=4, Tmax=24):
    utr, Ttr, ltr, C = lti_task(6000, V, d, Tmin, Tmax, p_dis, g)
    ute, Tte, lte, _ = lti_task(3000, V, d, Tmin, Tmax, p_dis, g)
    Xtr, Xte = lti_run(A, B, utr, Ttr), lti_run(A, B, ute, Tte)
    Y = torch.nn.functional.one_hot(ltr, V).double()
    Xa = torch.cat([Xtr, torch.ones(len(Xtr), 1)], 1)
    Wr = torch.linalg.solve(Xa.T @ Xa + 1e-3 * torch.eye(Xa.shape[1]), Xa.T @ Y)
    pred = (torch.cat([Xte, torch.ones(len(Xte), 1)], 1) @ Wr).argmax(1)
    return float((pred == lte).double().mean())


def e1():
    g = torch.Generator().manual_seed(1)
    N, d = 64, 16
    B = torch.randn(N, d, generator=g) / math.sqrt(d)
    fam = {}
    fam["uniform_leak_a0.05"] = torch.eye(N) * 0.95
    fam["uniform_leak_a0.3"] = torch.eye(N) * 0.7
    fam["hetero_leaks_logspaced"] = torch.diag(1 - torch.logspace(-2.5, 0, N).clamp(max=0.999))
    Q, _ = torch.linalg.qr(torch.randn(N, N, generator=g))
    fam["random_orthogonal_r0.99"] = Q * 0.99
    Bs = torch.zeros(N, d); Bs[:d] = torch.eye(d)            # 4-slot shift register of d-dim blocks
    Ssh = torch.zeros(N, N)
    for k in range(1, N // d):
        Ssh[k * d:(k + 1) * d, (k - 1) * d:k * d] = torch.eye(d)
    res = {}
    for p in (0.0, 0.25, 0.5):
        row = {}
        for name, A in fam.items():
            row[name] = ridge_eval(A, B, p, torch.Generator().manual_seed(11))
        row["shift_register_4slots"] = ridge_eval(Ssh, Bs, p, torch.Generator().manual_seed(11))
        res[f"p_dis={p}"] = row
    R["E1_LTI_best_ridge_accuracy"] = res
    print("E1 LTI, best linear readout, recall at T in [4,24], chance 0.125")
    for k, row in res.items():
        print("  ", k, {n: round(v, 3) for n, v in row.items()})


def e1c():
    """Swap twins (Prop 1a/1b): content c at lag T, one distractor d at lag j < T, and its twin with c and d
    exchanged. With a fixed linear readout both twins are correct iff M(T) > M(j), where M(t) is the summed
    pairwise readout margin at lag t. Readout = ridge fit on the no-distractor task (variable T)."""
    g = torch.Generator().manual_seed(21)
    N, d, V, Tmin, Tmax = 64, 16, 8, 4, 24
    B = torch.randn(N, d, generator=g) / math.sqrt(d)
    Q, _ = torch.linalg.qr(torch.randn(N, N, generator=g))
    fam = {"uniform_leak_a0.05": (torch.eye(N) * 0.95, B), "uniform_leak_a0.3": (torch.eye(N) * 0.7, B),
           "hetero_leaks_logspaced": (torch.diag(1 - torch.logspace(-2.5, 0, N).clamp(max=0.999)), B),
           "random_orthogonal_r0.99": (Q * 0.99, B)}
    res = {}
    for name, (A, Bm) in fam.items():
        utr, Ttr, ltr, C = lti_task(6000, V, d, Tmin, Tmax, 0.0, torch.Generator().manual_seed(11))
        X = lti_run(A, Bm, utr, Ttr)
        Y = torch.nn.functional.one_hot(ltr, V).double()
        Xa = torch.cat([X, torch.ones(len(X), 1)], 1)
        Wr = torch.linalg.solve(Xa.T @ Xa + 1e-3 * torch.eye(Xa.shape[1]), Xa.T @ Y)
        ok = tot = 0
        for _ in range(2000):
            c, dd = torch.randperm(V, generator=g)[:2].tolist()
            T = int(torch.randint(Tmin + 1, Tmax + 1, (1,), generator=g))
            j = int(torch.randint(Tmin, T, (1,), generator=g))       # distractor lag in the window, j < T
            both = True
            for a_, b_ in ((c, dd), (dd, c)):
                u = torch.zeros(1, T + 1, d)
                u[0, 0] = C[a_]
                u[0, T - j] = C[b_]
                x = lti_run(A, Bm, u, torch.tensor([T]))
                pred = int((torch.cat([x, torch.ones(1, 1)], 1) @ Wr).argmax())
                both &= pred == a_
            ok += both; tot += 1
        res[name] = ok / tot
    R["E1c_swap_twin_pair_correct_one_distractor"] = res
    print("E1c swap-twin pair-correct, one distractor in window:", {k: round(v, 3) for k, v in res.items()})


def e1b():
    worst = -1.0
    for m in range(1, 9):
        for k in range(m, 65):
            for a in torch.linspace(0, 1, 2001):
                x = 1 - float(a)
                s = (1 - x ** m) + x ** k
                worst = max(worst, s)
    R["E1b_max_entry_plus_retention"] = worst
    print(f"E1b max over a, m<=k of entry+retention = {worst:.12f} (bound 1)")


# ---------------------------------------------------------------- E2: surprise-only gating
def cued_seqs(n, L, V, d, g):
    C = codes(V + 1, d, torch.Generator().manual_seed(3))     # last code = CUE
    tok = torch.randint(0, V, (n, L), generator=g)
    pos = torch.randint(1, L - 6, (n,), generator=g)
    ar = torch.arange(n)
    tok[ar, pos] = V                                          # CUE
    lab = tok[ar, pos + 1].clone()
    return tok, pos, lab, C


def e2():
    V, d, L = 8, 16, 24
    g = torch.Generator().manual_seed(5)
    tok, pos, lab, C = cued_seqs(20000, L, V, d, g)
    U = C[tok]
    Xp, Xn = U[:, :-1].reshape(-1, d), U[:, 1:].reshape(-1, d)
    Xa = torch.cat([Xp, torch.ones(len(Xp), 1)], 1)
    P = torch.linalg.solve(Xa.T @ Xa + 1e-6 * torch.eye(d + 1), Xa.T @ Xn)   # learned next-input predictor
    tok, pos, lab, _ = cued_seqs(8000, L, V, d, torch.Generator().manual_seed(6))
    U = C[tok]
    pred = torch.cat([torch.zeros(len(U), 1, d), torch.cat([U[:, :-1], torch.ones(len(U), L - 1, 1)], 2) @ P], 1)
    s = ((U - pred) ** 2).sum(2)                               # surprise per step
    ar = torch.arange(len(U))
    s_cued = s[ar, pos + 1]
    after = torch.arange(L)[None] > (pos + 1)[:, None]
    isval = tok < V
    s_dis = s[after & isval]
    # (i) learned linear predictor: Kolmogorov-Smirnov distance between the two surprise distributions
    def ks(a, b):
        v = torch.sort(torch.cat([a, b])).values
        Fa = torch.searchsorted(torch.sort(a).values, v, right=True).double() / len(a)
        Fb = torch.searchsorted(torch.sort(b).values, v, right=True).double() / len(b)
        return float((Fa - Fb).abs().max())
    ks_learned = ks(s_cued, s_dis)
    # (ii) Bayes predictor for i.i.d. values: constant (mean value code). Surprise is then a function of the
    # token alone, so cued and distractor surprise are identically distributed (exact TV over the 8 values).
    mu = C[:V].mean(0)
    sb = ((U - mu) ** 2).sum(2)
    sb_c, sb_d = sb[ar, pos + 1], sb[after & isval]
    vals = torch.unique(torch.round(sb[isval] * 1e9))
    pc = torch.stack([(torch.round(sb_c * 1e9) == v).double().mean() for v in vals])
    pd = torch.stack([(torch.round(sb_d * 1e9) == v).double().mean() for v in vals])
    tv = 0.5 * float((pc - pd).abs().sum())
    s = sb
    # surprise-threshold gates (both directions), single slot, overwrite on entry
    best = 0.0
    for th in torch.quantile(s.flatten(), torch.linspace(0.01, 0.99, 99)):
        for sign in (1, -1):
            gate = (sign * (s - th) > 0) & isval & (torch.arange(L)[None] > pos[:, None])
            last = torch.where(gate, torch.arange(L)[None].expand_as(gate), torch.full_like(tok, -1)).max(1).values
            held = torch.where(last >= 0, tok[ar, last.clamp(min=0)], torch.full_like(lab, -1))
            best = max(best, float((held == lab).double().mean()))
    rel = 1.0   # relevance gate: g_t = [token_{t-1} == CUE]; enters exactly the cued item, then protected
    gate = torch.zeros_like(tok, dtype=torch.bool)
    gate[ar, pos + 1] = True
    held = tok[ar, pos + 1]
    rel = float((held == lab).double().mean())
    R["E2_surprise_gate"] = dict(tv_bayes_cued_vs_distractor=tv, ks_learned_cued_vs_distractor=ks_learned, best_surprise_threshold_acc=best,
                                 relevance_gate_acc=rel, mean_s_cued=float(s_cued.mean()), mean_s_dis=float(s_dis.mean()))
    print(f"E2 Bayes-predictor TV(cued, distractor) = {tv:.3f} (sampling noise only); learned-predictor KS = {ks_learned:.3f}; best surprise-threshold acc = {best:.3f};"
          f" relevance gate acc = {rel:.3f} (chance 0.125)")


# ---------------------------------------------------------------- E3: HPM sufficiency (unit-wise latch)
class HPM:
    """Unit-wise latch medium. z = [slots (K*d) | free (F)]. a_i in {0,1}: 0 = held (copy), 1 = free (update).
    Free part: z_free' = tanh(W z + B u). Entry: slot block a := 0 after loading content. Release: a := 1."""

    def __init__(self, K, d, F, din, g):
        self.K, self.d, self.F = K, d, F
        N = K * d + F
        self.W = torch.randn(N, N, generator=g) * 0.9 / math.sqrt(N)
        self.B = torch.randn(N, din, generator=g)
        self.N = N

    def step(self, z, u, a, load=None):
        v = torch.tanh(z @ self.W.T + u @ self.B.T)
        if load is not None:                                   # entry: free slot block takes the content
            k, c = load
            v = v.clone()
            v[..., k * self.d:(k + 1) * self.d] = c
        return (1 - a) * z + a * v


def e3():
    g = torch.Generator().manual_seed(9)
    K, d, F, din = 4, 16, 32, 16
    m = HPM(K, d, F, din, g)
    C = codes(8, d, torch.Generator().manual_seed(7))
    a = torch.ones(m.N)
    z = torch.zeros(m.N)
    c = C[3]
    z = m.step(z, torch.zeros(din), a, load=(0, c))            # entry into slot 0
    a = a.clone(); a[:d] = 0                                   # slot 0 held
    us = [C[torch.randint(0, 8, (1,), generator=g)].squeeze(0).clone().requires_grad_(True) for _ in range(64)]
    zt = z
    for u in us:
        zt = m.step(zt, u, a)
    persist = float((zt[:d] - c).abs().max())
    grads = torch.autograd.grad(zt[:d].sum(), us, allow_unused=True)
    prot = max(0.0 if gr is None else float(gr.abs().max()) for gr in grads)
    # releasability: open slot 0, one more input step, sensitivity of slot 0 to that input
    a2 = torch.ones(m.N)
    ur = C[5].clone().requires_grad_(True)
    zr = m.step(zt.detach(), ur, a2)
    rel = float(torch.autograd.grad(zr[:d].norm(), ur)[0].norm())
    # task: cued hold through D distractors, readout = nearest code to slot 0
    acc = {}
    for D in (4, 16, 64, 256):
        ok = 0
        for trial in range(200):
            gg = torch.Generator().manual_seed(1000 + trial)
            lab = int(torch.randint(0, 8, (1,), generator=gg))
            a = torch.ones(m.N); z = torch.zeros(m.N)
            z = m.step(z, C[lab], a, load=(0, C[lab])); a[:d] = 0
            for _ in range(D):
                z = m.step(z, C[int(torch.randint(0, 8, (1,), generator=gg))], a)
            ok += int((C @ z[:d]).argmax() == lab)
        acc[D] = ok / 200
    R["E3_HPM"] = dict(persistence_max_abs_err=persist, protection_max_abs_grad=prot,
                       release_sensitivity=rel, cued_hold_acc_by_D=acc)
    print(f"E3 HPM: persistence err = {persist:.1e}; protection max |d held / d u| = {prot:.1e};"
          f" release sensitivity = {rel:.3f}; acc by D = {acc}")


# ---------------------------------------------------------------- E4: composition needs holding
def e4():
    g = torch.Generator().manual_seed(13)
    n, M = 4000, 8
    res = {}
    for k in (1, 4, 8, 16, 64):
        v = torch.randint(0, M, (n,), generator=g)
        ops = torch.randint(0, 4, (n, k), generator=g)
        target = (v + ops.sum(1)) % M
        row = {}
        for rho in (1.0, 0.95, 0.85):
            sig = 0.0 if rho == 1.0 else 0.05
            th = 2 * math.pi * v.double() / M
            x = torch.stack([th.cos(), th.sin()], 1)
            for j in range(k):                                  # UPDATE: held vector rotated by operator
                ang = 2 * math.pi * ops[:, j].double() / M
                Rm = torch.stack([torch.stack([ang.cos(), -ang.sin()], 1), torch.stack([ang.sin(), ang.cos()], 1)], 1)
                x = rho * torch.einsum("nij,nj->ni", Rm, x) + sig * torch.randn(n, 2, generator=g)
            ang = torch.atan2(x[:, 1], x[:, 0]) % (2 * math.pi)
            dec = torch.round(ang / (2 * math.pi / M)).long() % M
            row[f"rho={rho},sigma={sig}"] = float((dec == target).double().mean())
            if sig > 0:   # small-noise theory: phase error ~ N(0, sigma^2 * sum_j rho^(-2j)); correct iff |err| < pi/M
                var = sig ** 2 * sum(rho ** (-2 * j) for j in range(1, k + 1))
                row[f"theory rho={rho}"] = math.erf((math.pi / M) / math.sqrt(2 * var))
        res[f"k={k}"] = row
    R["E4_chain"] = res
    print("E4 chain(k):", {k: {kk: round(vv, 3) for kk, vv in r.items()} for k, r in res.items()})


# ---------------------------------------------------------------- E5: monitor
def e5():
    g = torch.Generator().manual_seed(17)
    K, trials = 4, 20000
    res = {}
    for m_items in (2, 3, 4):
        over_blind = 0
        for _ in range(trials):
            held = [False] * K
            for _ in range(m_items):
                s = int(torch.randint(0, K, (1,), generator=g))
                if held[s]:
                    over_blind += 1
                held[s] = True
        # expected overwrites under blind uniform choice: sum over arrivals of E[occupancy fraction]
        exp, occ = 0.0, 0.0
        for _ in range(m_items):
            exp += occ / K
            occ = occ + (1 - occ / K)
        res[f"items={m_items}"] = dict(blind_overwrites_per_trial=over_blind / trials, theory=exp,
                                       monitor_aware=0.0)
    R["E5_monitor"] = res
    print("E5 monitor:", res)


if __name__ == "__main__":
    e1(); e1c(); e1b(); e2(); e3(); e4(); e5()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(R, indent=2, default=str))
    print("wrote", OUT)
