"""L2 cut 2: what breaks the spectral recovery first — noise or omission?

Exhaustive labeled tables are the ceiling's strongest assumption. Two cuts:
  noise: randomly remap a fraction of table entries to wrong values, then run
    the UNMODIFIED recover() across commutant seeds. Measures robustness of
    the exact-algebraic method to label noise (the realistic regime).
  omit: mask a fraction of entries. recover() asserts Latin rows/columns, so
    document the structural failure mode rather than silently filling.
No training. CPU minutes. Reference implementation untouched.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from group_from_table import recover
from l2_robustness import shuffled_table


def noisy(table, frac, seed):
    rng = np.random.default_rng(seed)
    n = len(table)
    out = table.copy()
    k = int(frac * n * n)
    idx = rng.choice(n * n, size=k, replace=False)
    flat = out.reshape(-1)
    cur = flat[idx]
    wrong = (cur + rng.integers(1, n, size=k)) % n
    flat[idx] = wrong
    return out


def recover_novalidate(table, seed):
    """Diagnostic copy of recover() with the exact-table validators removed.

    Tests whether the SPECTRAL search itself tolerates near-miss tables, as
    opposed to the validators rejecting them. Reference untouched.
    """
    n = len(table)
    target = np.arange(n)
    rng = np.random.default_rng(seed)
    commutant = np.zeros((n, n))
    for g, weight in enumerate(rng.normal(size=n)):
        cols = table[:, g]
        valid = (cols >= 0) & (cols < n)
        commutant[cols[valid], np.arange(n)[valid]] += weight
    commutant = (commutant + commutant.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(commutant)
    clusters = []
    start = 0
    for stop in range(1, n + 1):
        if stop == n or abs(eigenvalues[stop] - eigenvalues[start]) > 1e-8:
            clusters.append((start, stop))
            start = stop
    safe = np.clip(table, 0, n - 1)  # near-miss entries still index valid rows
    for start, stop in clusters:
        if stop - start != 4:
            continue
        basis = eigenvectors[:, start:stop]
        reps = np.stack([basis.T @ np.take(basis, safe[g], axis=0) for g in range(n)])
        scores = reps.reshape(n, 16) @ reps.reshape(n, 16).T
        np.fill_diagonal(scores, -np.inf)
        if 4 - scores.max() > 1e-3:
            closure = float(np.abs(reps[:, None] @ reps[None, :] - reps[safe]).max())
            orthogonality = float(np.abs(reps @ reps.transpose(0, 2, 1) - np.eye(4)).max())
            return reps, {"closure_error": closure, "orthogonality_error": orthogonality,
                          "template_margin": float(4 - scores.max()),
                          "exact": bool(closure < 1e-10 and orthogonality < 1e-10)}
    raise RuntimeError("No faithful four-dimensional invariant subspace found")


def attempt(table, seeds=8, novalidate=False):
    best = {"closure_error": float("inf"), "margin": -1.0, "success": False}
    for s in seeds if isinstance(seeds, list) else range(seeds):
        try:
            fn = recover_novalidate if novalidate else recover
            reps, evidence = fn(table, int(s))
            ok = evidence.get("exact", True)
            return {"success": bool(ok), "closure_error": evidence["closure_error"],
                    "orthogonality_error": evidence["orthogonality_error"],
                    "template_margin": evidence["template_margin"], "seed": int(s),
                    "validators": not novalidate}
        except Exception as e:
            best["last_error"] = type(e).__name__
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    result = {"scope": "diagnostic; reference group_from_table.py untouched",
              "noise": [], "omit": []}
    for name in ("A5", "S5"):
        table = shuffled_table(name, 100)
        n = len(table)
        for frac in (0.0, 0.005, 0.01, 0.02, 0.05):
            noisy_table = noisy(table, frac, 7) if frac else table
            for noval in (False, True):
                if frac == 0.0 and noval:
                    continue
                r = attempt(noisy_table, novalidate=noval)
                r.update({"group": name, "noise_frac": frac})
                result["noise"].append(r)
                tag = "novalidate" if noval else "validators"
                print(name, f"noise={frac:.3f}", tag, "OK" if r["success"] else "FAIL",
                      round(r.get("closure_error", -1), 6) if r["success"] else r.get("last_error"), flush=True)
        # Omission: structural probe, tiny mask; recover() validates Latin-ness.
        mask_frac = 0.01
        rng = np.random.default_rng(11)
        masked = table.copy()
        k = int(mask_frac * n * n)
        masked.reshape(-1)[rng.choice(n * n, size=k, replace=False)] = -1
        try:
            recover(masked, 100)
            mode = "unexpected-success"
        except Exception as e:
            mode = f"{type(e).__name__}: {str(e)[:120]}"
        result["omit"].append({"group": name, "mask_frac": mask_frac, "mode": mode})
        print(name, f"omit={mask_frac}", mode, flush=True)
    args.output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
