"""Revision 12 smoke test (spec Section 7). Settings and gates: preregistration_smoke.json.

  py experiments/smoke.py [--steps N] [--seeds 0 1 2] [--out results/smoke_rows.jsonl]

One row per (task, model, seed): parameters, size, accuracy, accuracy under phase and amplitude
scramble (oscillators), max |z|, NaN flag, substeps per sequence, train seconds. Resumable.
Then gates G1-G4 are evaluated exactly as preregistered and written to results/smoke_summary.json.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from osc import models as M  # noqa: E402
from osc import tasks as T  # noqa: E402

CFG = json.loads((ROOT / "experiments" / "preregistration_smoke.json").read_text())
KINDS = "ABCDEF"
TASKS = ("delayed_recall", "binding")


def accuracy(m, x, y, **kw):
    with torch.no_grad():
        return float((m(x, **kw).argmax(-1) == y).float().mean())


def one(task, kind, seed, steps, sizes):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(1000 + seed)
    m = M.build(kind, T.VOCAB, T.OUT, sizes[kind], CFG)
    opt = torch.optim.Adam(m.parameters(), lr=CFG["train"]["lr"])
    nan, mx, t0 = False, 0.0, time.perf_counter()
    for _ in range(steps):
        x, y, _ = T.make(task, CFG["train"]["batch"], CFG, g)
        loss = Fn.cross_entropy(m(x), y)
        if not torch.isfinite(loss):
            nan = True
            break
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), CFG["train"]["clip"])
        opt.step()
        mx = max(mx, m.max_abs)
    train_s = time.perf_counter() - t0
    ge = torch.Generator().manual_seed(9000 + seed)
    x, y, at = T.make(task, CFG["train"]["eval_batch"], CFG, ge)
    row = {"task": task, "model": kind, "seed": seed, "params": M.n_params(m), "size": sizes[kind],
           "nan": nan, "train_s": train_s, "steps": steps}
    row["acc"] = accuracy(m, x, y) if not nan else None
    if kind != "A" and not nan:
        torch.manual_seed(77 + seed)
        row["acc_phase"] = accuracy(m, x, y, intervene="phase", at=at)
        row["acc_amp"] = accuracy(m, x, y, intervene="amplitude", at=at)
        m(x[:200]); mx = max(mx, m.max_abs)
    row["max_abs"] = mx if kind != "A" else None
    row["substeps_per_seq"] = m.substeps_run
    row["nan"] = nan or (row["acc"] is None) or (mx != mx)
    return row


def gates(rows):
    def acc(task, kind, field="acc"):
        v = [r[field] for r in rows if r["task"] == task and r["model"] == kind and r.get(field) is not None]
        return mean(v) if v else float("nan")
    osc = [r for r in rows if r["model"] != "A"]
    g1 = all(not r["nan"] and r["max_abs"] is not None and r["max_abs"] < 1e3 for r in osc)
    g2 = all(acc(t, "C") >= 0.5 for t in TASKS)
    g3 = {t: max(acc(t, k) for k in "BCDEF") >= acc(t, "A") - 0.10 for t in TASKS}
    drop = acc("delayed_recall", "C") - acc("delayed_recall", "C", "acc_phase")
    table = {t: {k: {"acc": acc(t, k), "acc_phase": acc(t, k, "acc_phase"), "acc_amp": acc(t, k, "acc_amp")}
                 for k in KINDS} for t in TASKS}
    res = {"G1_stable": g1, "G2_learnable": g2, "G3_parity": all(g3.values()), "G3_by_task": g3,
           "G4_phase_used": drop >= 0.10, "G4_drop": drop}
    res["verdict_worth_full_study"] = all(res[k] for k in ("G1_stable", "G2_learnable", "G3_parity", "G4_phase_used"))
    return res, table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=CFG["train"]["steps"])
    ap.add_argument("--seeds", type=int, nargs="*", default=CFG["seeds"])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "smoke_rows.jsonl")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    target = M.n_params(M.build("C", T.VOCAB, T.OUT, CFG["oscillator"]["units"], CFG))
    sizes = {"C": CFG["oscillator"]["units"]}
    for k in "ABDEF":
        sizes[k], n = M.matched_size(k, T.VOCAB, T.OUT, target, CFG)
        assert abs(n - target) / target <= CFG["param_match_tolerance"], (k, n, target)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    have = set()
    if a.out.exists():
        for l in a.out.read_text().splitlines():
            if l.strip():
                r = json.loads(l); have.add((r["task"], r["model"], r["seed"]))
    with a.out.open("a") as f:
        for task in TASKS:
            for seed in a.seeds:
                for kind in KINDS:
                    if (task, kind, seed) in have:
                        continue
                    r = one(task, kind, seed, a.steps, sizes)
                    f.write(json.dumps(r) + "\n"); f.flush()
                    print(task, kind, seed, "acc", r["acc"], "phase", r.get("acc_phase"), f"{r['train_s']:.0f}s", flush=True)
    rows = [json.loads(l) for l in a.out.read_text().splitlines() if l.strip()]
    res, table = gates(rows)
    h = hashlib.sha256()
    for p in sorted([ROOT / "osc" / "models.py", ROOT / "osc" / "tasks.py", Path(__file__),
                     ROOT / "experiments" / "preregistration_smoke.json"]):
        h.update(p.read_bytes())
    summ = {"code_hash": h.hexdigest(), "target_params": target, "sizes": sizes, "steps": a.steps,
            "seeds": a.seeds, "gates": res, "table": table}
    (a.out.with_name(a.out.stem.replace("_rows", "") + "_summary.json")).write_text(json.dumps(summ, indent=2))
    print(json.dumps(res, indent=1))
