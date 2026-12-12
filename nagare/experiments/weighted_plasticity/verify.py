"""Numerical/discrete checks independent of the training runner. No model fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def check():
    rng = np.random.default_rng(142)
    # Exact support characterization for B=T^-1: B[j,l] allowed iff I_j subset I_l.
    supports = []
    for n, k in ((128, 8), (128, 16), (128, 32), (32, 30)):
        mask = np.zeros((n, n), dtype=bool)
        for offset in range(1, k // 2 + 1):
            mask[np.arange(n), (np.arange(n) + offset) % n] = True
            mask[np.arange(n), (np.arange(n) - offset) % n] = True
        allowed = np.array([[np.all(~mask[:, j] | mask[:, ell]) for ell in range(n)] for j in range(n)])
        assert np.array_equal(allowed, (mask.T.astype(int) @ mask.astype(int)) == k)
        if (n, k) != (32, 30):
            assert np.array_equal(allowed, np.eye(n, dtype=bool))
        else:
            assert allowed.sum() == 64  # antipodal columns have identical incident sets
        supports.append({"N": n, "degree": k, "allowed_inverse_transform_entries": int(allowed.sum())})
    # Minimum norm update satisfying H delta=0 and a'delta=e.
    protected = rng.normal(size=(3, 8))
    projector = np.eye(8) - np.linalg.pinv(protected) @ protected
    key = rng.normal(size=8)
    residual = .7
    direction = projector @ key
    update = residual * direction / (key @ direction)
    preservation = float(np.linalg.norm(protected @ update))
    new_error = float(abs(key @ update - residual))
    assert preservation < 1e-12 and new_error < 1e-12
    # Infeasible changing target at an exactly protected address.
    blocked_direction = float(np.linalg.norm(projector @ protected[0]))
    assert blocked_direction < 1e-12
    # With ridge>0, even k independent observations need not be recalled exactly.
    keys = np.diag([1., 1e-4])
    target = np.ones(2)
    ridge_solution = np.linalg.solve(keys.T @ keys + .01 * np.eye(2), keys.T @ target)
    ridge_error = float(np.linalg.norm(keys @ ridge_solution - target))
    assert ridge_error > .99
    return {"scope": "deterministic support checks and numerical lemma fixtures, not benchmark accuracy",
            "seed": 142, "sparse_coordinate_changes": supports,
            "protected_retrieval_change_norm": preservation, "new_constraint_residual": new_error,
            "infeasible_key_projected_norm": blocked_direction,
            "finite_ridge_independent_keys_error_norm": ridge_error,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "numpy_version": np.__version__, "python": sys.version.split()[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = check()
    if args.output:
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
