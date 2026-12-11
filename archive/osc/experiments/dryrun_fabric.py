"""Revision 12.5 dry run (spec Section 20): exercises the Stage-1 instruments end to end at tiny scale.

Models A (GRU), Cf (= C), G, H, R (omega = 0). Tasks: delayed recall with delay 20 (the smoke task) and
60 (a harder grade), and binding with 4 pairs. Per trained model: accuracy; acute interventions at
mid-sequence (relative-phase randomization, amplitude scramble, global rotation, state reset); random
rewiring of matched coupling edges; dynamics diagnostics on final states (energy, effective
dimensionality, amplitude-weighted coherence). One seed, short training: the numbers check the
instruments and decide nothing.

  py experiments/dryrun_fabric.py [--steps 300] --out <rows.jsonl>
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from osc import models as M  # noqa: E402
from osc import models_full as MF  # noqa: E402
from osc import tasks as T  # noqa: E402

CFG = json.loads((ROOT / "experiments" / "preregistration_smoke.json").read_text())
TASKS = {"recall20": ("delayed_recall", {"delay": 20}), "recall60": ("delayed_recall", {"delay": 60}),
         "binding4": ("binding", {"pairs": 4})}
KINDS = ("A", "Cf", "G", "H", "R")
INTERVENTIONS = ("phase", "amplitude", "global", "reset")


def task_cfg(name):
    base, over = TASKS[name]
    c = copy.deepcopy(CFG)
    c["tasks"][base].update(over)
    return base, c


def acc(m, x, y, **kw):
    with torch.no_grad():
        return float((m(x, **kw).argmax(-1) == y).float().mean())


def run_one(name, kind, steps, seed, sizes):
    base, cfg = task_cfg(name)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(1000 + seed)
    m = MF.build(kind, T.VOCAB, T.OUT, sizes[kind], CFG)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=CFG["train"]["lr"])
    t0 = time.perf_counter(); losses = []
    for _ in range(steps):
        x, y, _ = T.make(base, CFG["train"]["batch"], cfg, g)
        loss = Fn.cross_entropy(m(x), y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), CFG["train"]["clip"]); opt.step()
        losses.append(float(loss.detach()))
    ge = torch.Generator().manual_seed(9000 + seed)
    x, y, at = T.make(base, 1000, cfg, ge)
    row = {"task": name, "model": kind, "seed": seed, "steps": steps, "params": M.n_params(m),
           "size": sizes[kind], "train_s": time.perf_counter() - t0, "loss_first": losses[0],
           "loss_last": sum(losses[-20:]) / 20, "acc": acc(m, x, y)}
    if kind != "A":
        torch.manual_seed(77 + seed)
        for iv in INTERVENTIONS:
            row[f"acc_{iv}"] = acc(m, x, y, intervene=iv, at=at)
        row["acc_rewire"] = acc(MF.rewire(m, seed), x, y)
        with torch.no_grad():
            m(x)
        row.update(MF.diagnostics(*m.last_state))
        row["max_abs"] = m.max_abs
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(8)
    target = M.n_params(M.build("C", T.VOCAB, T.OUT, CFG["oscillator"]["units"], CFG))
    sizes = {"Cf": CFG["oscillator"]["units"]}
    for k in ("A", "G", "H", "R"):
        sizes[k], _ = MF.matched_size(k, T.VOCAB, T.OUT, target, CFG)
    rows = []
    for name in TASKS:
        for kind in KINDS:
            r = run_one(name, kind, a.steps, a.seed, sizes)
            rows.append(r)
            show = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                    if k.startswith("acc") or k in ("eff_dim", "coherence", "energy", "params")}
            print(name, kind, show, flush=True)
    a.out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
