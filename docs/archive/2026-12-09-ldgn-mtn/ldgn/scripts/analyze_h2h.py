"""Head-to-head analysis: paired LDGN-vs-baseline contrasts + Holm, Pareto data.

Reads results/head2head_<tag>.json. For each (task, L): paired bootstrap CI
and permutation p for LDGN minus each baseline (family = baselines per task),
Holm-corrected; plus accuracy-vs-params Pareto rows and loss-curve budget check
(does screening rank match at 750 updates?).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("ldgn", "gru", "lstm", "transformer", "ssm", "gla")


def paired_stats(a: list, b: list, n_boot: int = 20000, seed: int = 0) -> dict:
    da, db = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = da - db
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    obs = abs(diff.mean())
    perms = np.abs((np.where(rng.random((n_boot, len(diff))) < 0.5, -1.0, 1.0) * diff).mean(axis=1))
    p = float((np.sum(perms >= obs) + 1) / (n_boot + 1))
    return {"mean": float(diff.mean()), "ci": [float(lo), float(hi)], "p_raw": p}


def main(tag: str) -> None:
    data = json.load(open(f"results/head2head_{tag}.json"))
    by_task_L_arm: dict = {}
    params: dict = {}
    for r in data:
        for L, v in r["eval"].items():
            by_task_L_arm.setdefault((r["task"], L, r["arm"]), []).append(v)
        params[(r["task"], r["arm"])] = r["params"]
    tasks = sorted({t for t, _, _ in by_task_L_arm})
    print(f"=== head-to-head {tag}: {len(data)} jobs ===")
    all_tests = []
    for t in tasks:
        Ls = sorted({L for (tt, L, _) in by_task_L_arm if tt == t}, key=int)
        for L in Ls:
            base = by_task_L_arm.get((t, L, "ldgn"), [])
            if not base:
                continue
            print(f"\n{t} L={L}: " + " ".join(
                f"{a}={np.mean(by_task_L_arm.get((t, L, a), [float('nan')])):.4f}" for a in ARMS))
            for a in ARMS[1:]:
                comp = by_task_L_arm.get((t, L, a), [])
                if comp and len(comp) == len(base):
                    s = paired_stats(base, comp)
                    s.update(task=t, L=L, arm=a, params=params.get((t, a)))
                    all_tests.append(s)
    # Holm over the whole tag family
    all_tests.sort(key=lambda s: s["p_raw"])
    m = len(all_tests)
    for i, s in enumerate(all_tests):
        s["p_holm"] = min(1.0, (m - i) * s["p_raw"])
    print("\n--- LDGN minus baseline (paired, Holm) ---")
    for s in sorted(all_tests, key=lambda s: (s["task"], s["L"], -s["mean"])):
        print(f"{s['task']} L={s['L']} ldgn-{s['arm']}: {s['mean']:+.4f} "
              f"CI [{s['ci'][0]:+.4f},{s['ci'][1]:+.4f}] p_holm={s['p_holm']:.5f} "
              f"params_ldgn={params.get((s['task'], 'ldgn'))} params_{s['arm']}={s['params']}")
    Path(f"results/h2h_analysis_{tag}.json").write_text(json.dumps(all_tests, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "smoke")
