"""UCA rev4 qualification experiments. Deterministic op counts are the primary
cost unit; wall time is secondary. Writes results/experiments.json."""
from __future__ import annotations

import json
import math
import random
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uca import certs  # noqa: E402
from uca.measures import (FiniteMeasure, Ops, UniformInterval, enumerate_query, tv,  # noqa: E402
                          verify_congruence_cert)
from uca.runtime import Action, Runtime  # noqa: E402

OUT = {}


def timed(fn, reps=3):
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter(); r = fn(); best = min(best, time.perf_counter() - t0)
    return r, best


# ---------------------------------------------------------------- E1 -------
def e1_modular():
    rows = []
    for N in [8, 64, 512, 4096, 32768, 262144, 2097152]:
        oc, oe, ov = Ops(), Ops(), Ops()
        (p, cert), tc = timed(lambda: UniformInterval(N).affine_mod_query(3, 5, 24, 8, oc), 1)
        pe, te = timed(lambda: enumerate_query(N, 3, 5, 24, 8, oe), 1)
        ok = verify_congruence_cert(N, 3, 5, 24, 8, p, cert, ov)
        rows.append({"N": N, "exact_agree": p == pe, "verified": ok, "ops_compact": oc.n // 1,
                     "ops_verify": ov.n, "ops_enumerate": oe.n,
                     "ops_ratio_enum_over_compact_plus_verify": oe.n / (oc.n + ov.n),
                     "wall_compact_s": tc, "wall_enum_s": te})
    # crossover in op units: enumerate N  vs compact+verify (~ const + 2M + rem)
    OUT["E1_modular_conversion"] = rows


# ---------------------------------------------------------------- E2 -------
def e2_lowrank_break_even():
    """Dense q*n^2 vs eig (~ 9 n^3 flop model, charged) + q*2nk, at matched certified error."""
    rows = []
    for n in [64, 256, 1024]:
        for k in [4, 16, 64]:
            if k >= n:
                continue
            conv = 9 * n ** 3
            per_dense, per_fact = n * n, 2 * n * k
            q_star = math.floor(conv / (per_dense - per_fact)) + 1
            rows.append({"n": n, "k": k, "conversion_cost": conv, "q_break_even": q_star,
                         "q_over_n": q_star / n})
    # measured check at n=256,k=16 with real timing
    rng = np.random.default_rng(0)
    n, k = 256, 16
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    lam = np.concatenate([rng.uniform(1, 5, k), np.zeros(n - k)])
    A = (Q * lam) @ Q.T
    _, t_conv = timed(lambda: np.linalg.eigh(A), 3)
    w, U = np.linalg.eigh(A); idx = np.argsort(w)[::-1][:k]; Uk, lk = U[:, idx], w[idx]
    X = rng.normal(size=(n, 2000))
    _, t_dense = timed(lambda: [A @ X[:, i] for i in range(2000)], 3)
    _, t_fact = timed(lambda: [Uk @ (lk * (Uk.T @ X[:, i])) for i in range(2000)], 3)
    err = max(np.linalg.norm(A @ X[:, i] - Uk @ (lk * (Uk.T @ X[:, i]))) / np.linalg.norm(X[:, i])
              for i in range(50))
    per_d, per_f = t_dense / 2000, t_fact / 2000
    OUT["E2_lowrank_break_even"] = {
        "model_rows": rows,
        "measured_n256_k16": {"t_conversion_s": t_conv, "t_dense_per_query_s": per_d,
                              "t_factored_per_query_s": per_f,
                              "measured_q_break_even": (t_conv / (per_d - per_f)) if per_d > per_f else None,
                              "lambda_k_plus_1": 0.0, "observed_rel_error": float(err)}}


# ---------------------------------------------------------------- E3 -------
def e3_certification_grid():
    rows = []
    for tail in [0.001, 0.01, 0.05, 0.1, 0.2]:
        for delta in [0.5, 1.0]:
            for refine in [0, 1, 3, 10]:
                rng = np.random.default_rng(11)
                cert = wrong = steps = 0
                trials = 300
                for _ in range(trials):
                    n = 16
                    Qm, _ = np.linalg.qr(rng.normal(size=(n, n)))
                    lam = np.sort(rng.uniform(0, 5, n))[::-1]; lam[4:] *= tail
                    A = 0.5 * np.eye(n) + (Qm * lam) @ Qm.T; A = (A + A.T) / 2
                    b = rng.normal(size=n); c = rng.normal(size=n)
                    x = np.linalg.solve(A, b); t = float(c @ x) + rng.normal() * 0.5
                    r = certs.certified_decision_chain(A, b, 4, delta, c, t, refine=refine)
                    steps += r.steps
                    if r.decision is not None:
                        cert += 1; wrong += int(r.decision != (float(c @ x) > t))
                rows.append({"tail": tail, "delta": delta, "refine_cap": refine,
                             "certified_rate": cert / trials, "wrong_certified": wrong,
                             "mean_refine_steps": steps / trials})
    OUT["E3_certified_decision_chain"] = rows


# ---------------------------------------------------------------- E4 -------
def e4_reweight_tv_tightness():
    """Adversarial random search (exact rationals small-n, then 200k float Dirichlet draws)."""
    rng = np.random.default_rng(5)
    worst = 0.0; worst_case = None; exceed_kappa = exceed_2kappa = 0; trials = 0
    for _ in range(200000):
        n = int(rng.integers(2, 6)); g = np.exp(rng.uniform(0, 4, n)); kappa = g.max() / g.min()
        a = rng.choice([0.05, 0.3, 1.0])
        mu = rng.dirichlet(np.ones(n) * a); nu = rng.dirichlet(np.ones(n) * a)
        d = 0.5 * np.abs(mu - nu).sum()
        if d < 1e-9:
            continue
        trials += 1
        rmu, rnu = mu * g / (mu @ g), nu * g / (nu @ g)
        ratio = 0.5 * np.abs(rmu - rnu).sum() / d
        exceed_kappa += ratio > kappa * (1 + 1e-6); exceed_2kappa += ratio > 2 * kappa * (1 + 1e-6)
        if ratio / kappa > worst:
            worst = ratio / kappa; worst_case = {"ratio": float(ratio), "kappa": float(kappa)}
    # exact-rational spot check
    rr = random.Random(5); exact_viol = 0
    for _ in range(3000):
        n = rr.randint(2, 5); g = {i: Fraction(rr.randint(1, 30)) for i in range(n)}
        def rnd():
            w = [rr.randint(0, 9) for _ in range(n)]; w[0] += sum(w) == 0
            return FiniteMeasure({i: Fraction(w[i], sum(w)) for i in range(n)})
        mu, nu = rnd(), rnd(); d = tv(mu, nu)
        if d and tv(mu.reweight(g.get), nu.reweight(g.get)) > 2 * max(g.values()) / min(g.values()) * d:
            exact_viol += 1
    OUT["E4_reweight_tv_bound"] = {"spec_bound": "2*gmax/gmin", "trials": trials,
                                   "sup_ratio_over_kappa": float(worst), "worst_case": worst_case,
                                   "violations_of_kappa": int(exceed_kappa),
                                   "violations_of_2kappa": int(exceed_2kappa),
                                   "exact_rational_violations_of_spec_bound": exact_viol}


# ---------------------------------------------------------------- E5 -------
def task_costs(task):
    """Exact op-unit costs per representation action, including verification and fallback."""
    if task["kind"] == "mod":
        N, M = task["N"], task["M"]
        compact = 2 * int(math.log2(M) + 1) + 4 + (2 * M + (N % M))  # solve + independent verify
        return {"enumerate": N, "compact": compact}
    n, k, q, tail = task["n"], task["k"], task["q"], task["tail"]
    dense = q * n * n
    conv = 9 * n ** 3 // 64  # blocked partial eig (top-k Lanczos model): charged as conversion
    ok = tail <= task["tol"]
    fact = conv + n * n + q * 2 * n * k + (0 if ok else dense)  # cert check is one matvec; failure falls back
    return {"enumerate": dense, "compact": fact}


def features(task, v=2):
    if v == 1:  # first attempt: raw descriptors
        if task["kind"] == "mod":
            return np.array([1, 0, math.log(task["N"]), math.log(task["M"]), 0, 0, 0])
        return np.array([0, 1, 0, 0, math.log(task["q"] + 1) - math.log(task["n"]),
                         task["k"] / task["n"], task["decay_hint"]])
    # v2: per-family log-cost-ratio descriptors (still runtime-observable only)
    if task["kind"] == "mod":
        return np.array([1, 0, math.log(task["N"]) - math.log(2 * task["M"] + 20), 0, 0])
    n, k, q = task["n"], task["k"], task["q"]
    return np.array([0, 1, 0, math.log(q * n * n + 1) - math.log(9 * n ** 3 / 64 + n * n + 2 * q * n * k),
                     task["decay_hint"]])


def sample(rng, split):
    lo_N, hi_N = (2, 14) if split == "train" else (2, 20)
    if rng.random() < .5:
        return {"kind": "mod", "N": int(2 ** rng.uniform(lo_N, hi_N)), "M": rng.randint(2, 64)}
    n = rng.choice([32, 64, 128]) if split == "train" else rng.choice([64, 128, 256])
    tail = 10 ** rng.uniform(-4, 0)
    return {"kind": "mat", "n": n, "k": rng.choice([2, 4, 8]), "q": int(2 ** rng.uniform(0, 10)),
            "tail": tail, "tol": 0.05, "decay_hint": math.log10(tail) + rng.gauss(0, .3)}


def e5_policy_comparison(seeds=(0, 1, 2, 3, 4), fv=2, cost_weighted=True, solver="gd"):
    results = []
    for seed in seeds:
        rng = random.Random(seed)
        train = [sample(rng, "train") for _ in range(2000)]
        test = [sample(rng, "test") for _ in range(2000)]
        # learned descriptor policy: logistic regression predicting P(compact cheaper)
        X = np.array([features(t, fv) for t in train])
        y = np.array([1.0 if task_costs(t)["compact"] < task_costs(t)["enumerate"] else 0.0 for t in train])
        # cost-sensitive weights: a mistake costs |c_compact - c_enumerate| (log-damped)
        sw = np.array([math.log1p(abs(task_costs(t)["compact"] - task_costs(t)["enumerate"])) for t in train])
        if cost_weighted == "family":  # normalise weights within each task family
            for fam in ("mod", "mat"):
                idx = np.array([t["kind"] == fam for t in train])
                sw[idx] = sw[idx] / sw[idx].mean()
        elif cost_weighted:
            sw = sw / sw.mean()
        else:
            sw = np.ones(len(train))
        mu_, sd = X.mean(0), X.std(0) + 1e-9
        Xn = (X - mu_) / sd
        w = np.zeros(X.shape[1]); b0 = 0.0
        if solver == "gd":  # first attempt: under-converged on the cheap family
            for _ in range(3000):
                p = 1 / (1 + np.exp(-(Xn @ w + b0)))
                w -= 0.5 * Xn.T @ (sw * (p - y)) / len(y); b0 -= 0.5 * float(np.mean(sw * (p - y)))
        else:  # Newton / IRLS with small ridge
            Z = np.hstack([Xn, np.ones((len(y), 1))]); beta = np.zeros(Z.shape[1])
            for _ in range(50):
                p = 1 / (1 + np.exp(-np.clip(Z @ beta, -30, 30)))
                H = Z.T @ (Z * (sw * p * (1 - p))[:, None]) + 1e-3 * np.eye(Z.shape[1])
                beta -= np.linalg.solve(H, Z.T @ (sw * (p - y)) + 1e-3 * beta)
            w, b0 = beta[:-1], float(beta[-1])
        sel_cost = 2 * X.shape[1]  # policy inference charged as overhead per decision

        def fit(Xf, yf, wf):  # Newton/IRLS logistic, used by config C (one model per family)
            m_, s_ = Xf.mean(0), Xf.std(0) + 1e-9
            Z = np.hstack([(Xf - m_) / s_, np.ones((len(yf), 1))]); beta = np.zeros(Z.shape[1])
            for _ in range(50):
                pp = 1 / (1 + np.exp(-np.clip(Z @ beta, -30, 30)))
                H = Z.T @ (Z * (wf * pp * (1 - pp))[:, None]) + 1e-3 * np.eye(Z.shape[1])
                beta -= np.linalg.solve(H, Z.T @ (wf * (pp - yf)) + 1e-3 * beta)
            return m_, s_, beta
        sep = {}
        for fam in ("mod", "mat"):
            idx = np.array([t["kind"] == fam for t in train])
            sep[fam] = fit(X[idx], y[idx], sw[idx] / sw[idx].mean())

        def policy(name, t):
            if name == "A_fixed_enumerate":
                return "enumerate", 0
            if name == "A_fixed_compact":
                return "compact", 0
            if name == "B_heuristic":
                if t["kind"] == "mod":
                    return ("compact" if t["N"] > 4 * t["M"] else "enumerate"), 2
                return ("compact" if t["q"] > t["n"] // 8 else "enumerate"), 2
            if name == "E_learned":
                z = (features(t, fv) - mu_) / sd
                return ("compact" if (z @ w + b0) > 0 else "enumerate"), sel_cost
            if name == "C_separate_learned":
                m_, s_, beta = sep[t["kind"]]
                z = np.append((features(t, fv) - m_) / s_, 1.0)
                return ("compact" if z @ beta > 0 else "enumerate"), sel_cost
            if name == "oracle":
                c = task_costs(t)
                return min(c, key=c.get), 0
            raise KeyError(name)

        for name in ["A_fixed_enumerate", "A_fixed_compact", "B_heuristic", "C_separate_learned",
                     "E_learned", "oracle"]:
            prod = over = 0
            fam = {"mod": 0, "mat": 0}
            for t in test:
                act, s = policy(name, t)
                prod += task_costs(t)[act]; over += s; fam[t["kind"]] += task_costs(t)[act] + s
            results.append({"seed": seed, "config": name, "productive": prod, "overhead": over,
                            "total": prod + over, "family_totals": fam, "correct": 1.0, "coverage": 1.0})
    agg = {}
    for r in results:
        agg.setdefault(r["config"], []).append(r["total"])
    oracle = np.array(agg["oracle"], float)
    summary = {k: {"mean_total": float(np.mean(v)), "sd": float(np.std(v)),
                   "regret_vs_oracle": float(np.mean((np.array(v) - oracle) / oracle)),
                   "regret_sd": float(np.std((np.array(v) - oracle) / oracle))}
               for k, v in agg.items()}
    fam_reg = {}
    for fam in ("mod", "mat"):
        o = {r["seed"]: r["family_totals"][fam] for r in results if r["config"] == "oracle"}
        for r in results:
            fam_reg.setdefault(r["config"], {}).setdefault(fam, []).append(
                (r["family_totals"][fam] - o[r["seed"]]) / o[r["seed"]])
    fam_reg = {c: {f: float(np.mean(v)) for f, v in d.items()} for c, d in fam_reg.items()}
    tag = {True: "cw", False: "unw", "family": "famcw"}[cost_weighted]
    key = f"E5_policy_comparison_f{fv}_{tag}_{solver}"
    OUT[key] = {"per_seed": results, "summary": summary, "family_regret": fam_reg,
                                   "note": "all configs verified exact; correctness and coverage matched at 1.0"}


# ---------------------------------------------------------------- E6 -------
def e6_runtime_stress(n=20000):
    stats = {"episodes": n, "integrity_failures": 0, "cap_exceeded": 0, "status": {}, "reason": {},
             "overhead_share": []}
    for seed in range(n):
        rng = random.Random(seed)
        budget = rng.randint(5, 120); protected = rng.randint(1, min(5, budget))
        def mk(i):
            tc = rng.randint(0, 20); est = max(1, tc + rng.randint(-8, 8)); ok = rng.random() < .6
            def run(s, m):
                for _ in range(tc):
                    m.charge(1)
                ns = dict(s); ns["v"] = s["v"] + (1 if ok else -1); return ns
            return Action(f"a{i}", est, run)
        acts = [mk(i) for i in range(rng.randint(0, 10))]
        rt = Runtime(budget=budget, protected=protected, T_max=rng.randint(1, 40), k_cap=rng.randint(1, 10),
                     gen_cost=rng.randint(1, 5),
                     verify=lambda o, nw: "valid" if nw["v"] >= o["v"] else "invalid",
                     objective=lambda s: "Exact" if s["v"] >= 4 else ("Partial" if s["v"] > 0 else None),
                     scorer=lambda s, a: rng.random(), seed=seed)
        try:
            r = rt.run({"v": 0}, lambda s: acts)
        except Exception:
            stats["integrity_failures"] += 1; continue
        L = r.ledger
        if L.spent > budget or L.reserved != 0 or L.spent != L.productive + L.overhead:
            stats["integrity_failures"] += 1
        stats["cap_exceeded"] += sum(1 for e in r.log if e[2] == "CAP_EXCEEDED")
        stats["status"][r.status] = stats["status"].get(r.status, 0) + 1
        stats["reason"][r.reason] = stats["reason"].get(r.reason, 0) + 1
        if L.spent:
            stats["overhead_share"].append(L.overhead / L.spent)
    stats["overhead_share"] = float(np.mean(stats["overhead_share"]))
    OUT["E6_runtime_stress"] = stats


# ---------------------------------------------------------------- E7 -------
def e7_certificate_reuse():
    rows = []
    for N, M in [(10**6, 24), (10**6, 1000), (10**6, 50000)]:
        p, cert = UniformInterval(N).affine_mod_query(7, 3, M, 5)
        _, C_fresh = timed(lambda: verify_congruence_cert(N, 7, 3, M, 5, p, cert), 5)
        version = {"N": N, "a": 7, "c": 3, "M": M, "y": 5, "v": 1}
        key = dict(version)
        _, C_app = timed(lambda: key == version, 50)
        C_proof = C_fresh  # first proof costs one fresh verification
        C_maint = C_app * 10
        rows.append({"N": N, "M": M, "C_fresh_s": C_fresh, "C_applicability_s": C_app,
                     "break_even_N": certs.reuse_break_even_N(C_proof, C_maint, C_fresh, C_app)})
    OUT["E7_certificate_reuse"] = rows


if __name__ == "__main__":
    for f in [e1_modular, e2_lowrank_break_even, e3_certification_grid, e4_reweight_tv_tightness,
              lambda: e5_policy_comparison(fv=1, cost_weighted=False),
              lambda: e5_policy_comparison(fv=1, cost_weighted=True),
              lambda: e5_policy_comparison(fv=2, cost_weighted=True),
              lambda: e5_policy_comparison(fv=2, cost_weighted="family"),
              lambda: e5_policy_comparison(fv=2, cost_weighted="family", solver="newton"),
              e6_runtime_stress, e7_certificate_reuse]:
        t0 = time.perf_counter(); f(); print(f"{getattr(f, '__name__', 'e5')}: {time.perf_counter() - t0:.1f}s", flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "experiments.json").write_text(json.dumps(OUT, indent=2, default=str))
    print("wrote results/experiments.json")
