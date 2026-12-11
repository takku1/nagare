"""Dry run of the full-study readouts G and H (rev12 Section 8): a short training on both smoke tasks,
with the same interventions. Checks the pipeline end to end; its numbers decide nothing.

  py experiments/dryrun_full.py [--steps 150] [--out <path>]
"""
import argparse
import json
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import smoke  # noqa: E402
from osc import models as M  # noqa: E402
from osc import models_full as MF  # noqa: E402
from osc import tasks as T  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    cfg = smoke.CFG
    smoke.M = types.SimpleNamespace(build=MF.build, n_params=M.n_params)   # route builds through G/H
    target = M.n_params(M.build("C", T.VOCAB, T.OUT, cfg["oscillator"]["units"], cfg))
    sizes = {"C": cfg["oscillator"]["units"]}
    for k in "AGH":
        sizes[k], n = MF.matched_size(k, T.VOCAB, T.OUT, target, cfg)
    rows = []
    for task in smoke.TASKS:
        for k in "ACGH":
            r = smoke.one(task, k, 0, a.steps, sizes)
            rows.append(r)
            print(task, k, "size", sizes[k], "params", r["params"], "acc", r["acc"], "phase", r.get("acc_phase"),
                  "amp", r.get("acc_amp"), f"{r['train_s']:.0f}s", flush=True)
    a.out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
