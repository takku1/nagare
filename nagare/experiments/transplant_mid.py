"""Intermediate-state transplant on saved composition checkpoints (results/ckpt/compose) + trained-scalar audit.
[DEV] seeds 100-102.  py experiments/transplant_mid.py  -> results/transplant_mid.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdm import probes  # noqa: E402
from rdm.core import build_core  # noqa: E402
from rdm.tasks import OUT, VOCAB  # noqa: E402


def scalars(m):
    nn = torch.nn.functional
    r = dict(eta=float(nn.softplus(m.eta_raw)), lam_min=float(torch.sigmoid(m.lam_raw).min()),
             lam_max=float(torch.sigmoid(m.lam_raw).max()))
    if m.now != "none":
        cn2 = (m.now_c[m.nb] ** 2).sum(1)
        r.update(beta=float(nn.softplus(m.now_beta_raw)), c_row_sq_min=float(cn2.min()), c_row_sq_max=float(cn2.max()))
        if m.gated:
            r["rho"] = float(torch.sigmoid(m.now_rate_raw))
    return r


def main():
    out = ROOT / "results" / "transplant_mid.jsonl"
    rows = []
    for f in sorted((ROOT / "results" / "ckpt" / "compose").glob("*.pt")):
        parts = f.stem.split("_")
        arm, teacher, s = parts[0], parts[1], int(parts[-1])
        task = parts[2] if len(parts) == 5 else "bindperm2g"
        m = build_core(arm, VOCAB, OUT, 64)
        m.load_state_dict(torch.load(f, map_location="cpu")); m.eval()
        base = dict(arm=arm, teacher=teacher, train_task=task, seed=s)
        rows.append(dict(probe="scalars", **base, **scalars(m)))
        for r in probes.intermediate_transplant(m, s):
            rows.append(dict(**base, **r))
            print(arm, task, s, r["carrier"], f"intact {r['intact_acc']:.2f} | donor-follow trained {r['diff_trained_follow_donor']:.2f} "
                  f"heldcross {r['diff_heldcross_follow_donor']:.2f} | same-int {r['same_acc']:.2f} | reset {r['reset_acc']:.2f}", flush=True)
    with out.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
