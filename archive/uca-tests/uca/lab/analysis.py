"""Acceptance and gate functions computed from rows (rev10 Section 7, items 2 and 6).

rev11 adds ``task_cost``, ``J`` and ``admit`` (S3, S20). Preregistrations name these functions. Each has layer-L tests on synthetic rows with
known answers (tests/lab/). Rows carry: seed, arm, topo, found, exact, ops, gen_ops,
checks, cap_hit, wall_s.
"""
from __future__ import annotations

from statistics import mean

HELD = {"balanced3", "irregular", "shared"}
NONCHAIN = {"balanced2", "balanced3", "irregular", "shared"}


def accept_r8b(row) -> bool:
    """Preregistered R8b acceptance: exact identity (independent verifier) with <= op budget."""
    return bool(row["found"] and row["exact"] and row["ops"] is not None and row["ops"] <= row["gen_ops"])


def select(rows, seed=None, arm=None, topos=None):
    return [r for r in rows if (seed is None or r["seed"] == seed) and (arm is None or r["arm"] == arm)
            and (topos is None or r["topo"] in topos)]


def summary(rows, accept=accept_r8b):
    if not rows:
        return {"n": 0, "coverage": 0.0, "mean_checks": 0.0, "mean_ms": 0.0, "cap_hits": 0, "verify_failures": 0}
    return {"n": len(rows), "coverage": sum(accept(r) for r in rows) / len(rows),
            "mean_checks": mean(r["checks"] for r in rows), "mean_ms": 1000 * mean(r["wall_s"] for r in rows),
            "cap_hits": sum(bool(r["cap_hit"]) for r in rows),
            "verify_failures": sum(bool(r["found"] and not r["exact"]) for r in rows),
            "over_budget": sum(bool(r["found"] and r["exact"] and r["ops"] > r["gen_ops"]) for r in rows)}


def _best(rows, seed, arms, topos, accept):
    return max(arms, key=lambda a: (summary(select(rows, seed, a, topos), accept)["coverage"],
                                    -summary(select(rows, seed, a, topos), accept)["mean_checks"]))


def gates_r8b(rows, accept=accept_r8b, matched=False):
    """R8b gates as preregistered. matched=True adds the rev10 C6 check (learned vs heuristic on the same search)."""
    seeds = sorted({r["seed"] for r in rows})
    g = {k: [] for k in ("R8b-Q", "R8b-MATH", "R8b-LEARN", "R8b-ECON", "R8b-INT")}
    if matched:
        g["MATCHED"] = []
    S = lambda seed, arm, topos=None: summary(select(rows, seed, arm, topos), accept)
    for s in seeds:
        ch = S(s, "B", {"chain"})
        g["R8b-Q"].append(ch["coverage"] == 1.0 and ch["verify_failures"] == 0 and ch["cap_hits"] == 0)
        g["R8b-MATH"].append(max(S(s, "C", NONCHAIN)["coverage"], S(s, "D", NONCHAIN)["coverage"])
                             >= S(s, "B", NONCHAIN)["coverage"] + 0.05)
        m = _best(rows, s, "BCD", HELD, accept); l = _best(rows, s, "EF", HELD, accept)
        sm, lm, h = S(s, m, HELD), S(s, l, HELD), S(s, "H", HELD)
        g["R8b-LEARN"].append(lm["coverage"] >= sm["coverage"] and lm["mean_checks"] <= 0.8 * sm["mean_checks"]
                              and lm["mean_checks"] <= 0.9 * h["mean_checks"])
        g["R8b-ECON"].append(lm["mean_ms"] <= sm["mean_ms"])
        g["R8b-INT"].append(all(S(s, a)["verify_failures"] == 0 for a in {r["arm"] for r in select(rows, s)}))
        if matched:
            hm = S(s, {"E": "Hc", "F": "H"}[l], HELD)
            g["MATCHED"].append(lm["coverage"] >= hm["coverage"] and lm["mean_checks"] <= 0.9 * hm["mean_checks"])
    return {k: {"per_seed": v, "pass": bool(v) and all(v)} for k, v in g.items()}


# ---- rev11 (Section 2.2 S20, Section 2.4 S3) ------------------------------------------------------
def task_cost(row, *, lam=1.0, penalty, accept=accept_r8b):
    """Ledger cost of one row: lam*checks + ops if accepted, else lam*checks + penalty (S20)."""
    spent = lam * row["checks"]
    return spent + row["ops"] if accept(row) else spent + penalty


def J(rows, *, lam=1.0, penalty, accept=accept_r8b):
    """Mean ledger cost over every task, failures included at their failure cost."""
    return mean(task_cost(r, lam=lam, penalty=penalty, accept=accept) for r in rows) if rows else 0.0


def coverage(rows, accept=accept_r8b):
    return sum(accept(r) for r in rows) / len(rows) if rows else 0.0


def admit(rows_k, rows_h, *, delta, penalty, lam=1.0, accept=accept_r8b, task=lambda r: r["task"]):
    """The S3 admission rule on paired held-out rows of a component k and its matched alternative h:
    cov(k) >= cov(h); J(k) <= (1-delta) J(h) with failures at their failure cost; objective (ii),
    mean returned cost on tasks both solve, no worse. Returns the three verdicts and the numbers."""
    hk = {task(r): r for r in rows_k}; hh = {task(r): r for r in rows_h}
    if set(hk) != set(hh):
        raise ValueError("admission compares the same tasks for both arms")
    both = [t for t in hk if accept(hk[t]) and accept(hh[t])]
    ck, ch = coverage(rows_k, accept), coverage(rows_h, accept)
    jk = J(rows_k, lam=lam, penalty=penalty, accept=accept); jh = J(rows_h, lam=lam, penalty=penalty, accept=accept)
    ok_k = mean(hk[t]["ops"] for t in both) if both else 0.0
    ok_h = mean(hh[t]["ops"] for t in both) if both else 0.0
    v = {"coverage": ck >= ch, "cost": jk <= (1 - delta) * jh, "objective_ii": ok_k <= ok_h}
    return {**v, "admit": all(v.values()), "cov_k": ck, "cov_h": ch, "J_k": jk, "J_h": jh,
            "ops_k_jointly_solved": ok_k, "ops_h_jointly_solved": ok_h, "jointly_solved": len(both)}
