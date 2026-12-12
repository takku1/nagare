"""L2 stripping cut 1: how load-bearing are the recovery priors? (diagnostic copy)

Copies the table construction + commutant search from group_from_table.py and
instruments it instead of filtering to dim==4 on the first hit:
  (a) tabulate EVERY eigenspace cluster (dim, closure, orthogonality, margin,
      faithfulness) for one shuffled table -> is dim==4 uniquely selectable
      without the prior?
  (b) multi-seed robustness: same table, 20 commutant seeds -> success rate.
No training. CPU minutes. Reference implementation untouched.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from group_from_table import group


def shuffled_table(name, seed):
    _, original = group(name)
    n = len(original)
    rng = np.random.default_rng(seed)
    shuffle = rng.permutation(n)
    inverse = np.argsort(shuffle)
    table = inverse[original.numpy()[shuffle[:, None], shuffle[None, :]]]
    return table


def clusters(table, seed):
    n = len(table)
    rng = np.random.default_rng(seed)
    commutant = np.zeros((n, n))
    for g, weight in enumerate(rng.normal(size=n)):
        commutant[table[:, g], np.arange(n)] += weight
    commutant = (commutant + commutant.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(commutant)
    out = []
    start = 0
    bounds = []
    for stop in range(1, n + 1):
        if stop == n or abs(eigenvalues[stop] - eigenvalues[start]) > 1e-8:
            bounds.append((start, stop))
            start = stop
    for start, stop in bounds:
        d = stop - start
        basis = eigenvectors[:, start:stop]
        reps = []
        for g in range(n):
            acted = np.empty_like(basis)
            acted[table[g]] = basis
            reps.append(basis.T @ acted)
        reps = np.stack(reps)
        closure = float(np.abs(reps[:, None] @ reps[None, :] - reps[table]).max())
        orth = float(np.abs(reps @ reps.transpose(0, 2, 1) - np.eye(d)).max())
        flat = reps.reshape(n, d * d)
        scores = flat @ flat.T
        iu = np.triu_indices(n, 1)
        margin = float(d - scores[iu].max())
        faithful = bool((scores[iu] < d - 1e-3).all())
        out.append({"dim": d, "closure_error": closure, "orthogonality_error": orth,
                    "margin": margin, "faithful": faithful,
                    "eigenvalue": float(eigenvalues[start])})
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()
    result = {"scope": "diagnostic copy; reference group_from_table.py untouched",
              "tables": []}
    for name in ("A5", "S5"):
        for tseed in (100, 101, 102):
            table = shuffled_table(name, tseed)
            full = clusters(table, tseed + 100)
            faithful_dims = sorted({c["dim"] for c in full if c["faithful"] and c["closure_error"] < 1e-10})
            succ = 0
            tried = []
            for s in range(args.seeds):
                try:
                    cl = clusters(table, s)
                    hit = [c for c in cl if c["dim"] == 4 and c["faithful"] and c["closure_error"] < 1e-10 and c["margin"] > 1e-3]
                    if hit:
                        succ += 1
                    tried.append(True)
                except Exception:
                    tried.append(False)
            result["tables"].append({"group": name, "table_seed": tseed,
                                     "n_clusters": len(full),
                                     "cluster_dims": sorted(c["dim"] for c in full),
                                     "faithful_dims_closure_ok": faithful_dims,
                                     "commutant_seeds_tried": args.seeds,
                                     "seeds_with_faithful_4d": succ})
            print(name, tseed, "clusters", len(full), "dims", sorted(c["dim"] for c in full),
                  "faithful-dims", faithful_dims, "robust", f"{succ}/{args.seeds}", flush=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
