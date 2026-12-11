"""Geometry experiment (preregistration_geometry.json): is the memory advantage geometric rather than
oscillatory? Decides whether rev13 becomes canonical.

  py experiments/geometry.py run --seed S       # one seed's rows -> results/geometry_rows_S.jsonl (resumable)
  py experiments/geometry.py analyse            # criteria T1, T2, T4, T5 and descriptives -> results/geometry_summary.json
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from statistics import mean, stdev

import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from osc import controls as Ct  # noqa: E402
from osc import models as M  # noqa: E402
from osc import models_full as MF  # noqa: E402
from osc import tasks_geo as TG  # noqa: E402

PRE = json.loads((ROOT / "experiments" / "preregistration_geometry.json").read_text())
CFG = json.loads((ROOT / "experiments" / "preregistration_smoke.json").read_text())
KINDS = list(PRE["models"])
CONVENTIONAL = ("A", "IRNN", "ORNN", "LRU")
GEOMETRIC = ("Cf", "R", "Hq", "N")
COMPLEX = ("Cf", "R", "Hq", "N", "Fz")
INTERVENTIONS = ("phase", "amplitude", "global")


def acc(m, x, y, **kw):
    with torch.no_grad():
        return float((m(x, **kw).argmax(-1) == y).float().mean())


def sizes():
    target = M.n_params(M.build("C", TG.VOCAB, TG.OUT, 48, CFG))
    out = {}
    for k in KINDS:
        out[k], n = (48, target) if k == "Cf" else Ct.matched_size(k, TG.VOCAB, TG.OUT, target, CFG)
        assert abs(n - target) / target <= 0.15, (k, n)
    return out


def one(task, kind, seed, sz):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(1000 + seed)
    m = Ct.build(kind, TG.VOCAB, TG.OUT, sz[kind], CFG)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=PRE["lr"])
    t0 = time.perf_counter(); curve = []
    for step in range(PRE["steps"]):
        x, y, _ = TG.TASKS[task](PRE["batch"], g)
        loss = Fn.cross_entropy(m(x), y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), PRE["clip"]); opt.step()
        if step % 50 == 0 or step == PRE["steps"] - 1:
            curve.append(round(float(loss.detach()), 4))
    ge = torch.Generator().manual_seed(9000 + seed)
    x, y, at = TG.TASKS[task](PRE["eval_n"], ge)
    row = {"task": task, "model": kind, "seed": seed, "params": M.n_params(m), "size": sz[kind],
           "train_s": time.perf_counter() - t0, "loss_curve": curve, "acc": acc(m, x, y)}
    if kind in COMPLEX:
        torch.manual_seed(77 + seed)
        for iv in INTERVENTIONS:
            row[f"acc_{iv}"] = acc(m, x, y, intervene=iv, at=at)
        with torch.no_grad():
            m(x[:500])
        row.update(MF.diagnostics(*m.last_state)); row["max_abs"] = m.max_abs
    return row


def run(seed):
    torch.set_num_threads(4)
    out = ROOT / "results" / f"geometry_rows_{seed}.jsonl"
    have = set()
    if out.exists():
        have = {(r["task"], r["model"]) for r in map(json.loads, filter(str.strip, out.read_text().splitlines()))}
    sz = sizes()
    with out.open("a") as f:
        for task in PRE["tasks"]:
            for kind in KINDS:
                if (task, kind) in have:
                    continue
                r = one(task, kind, seed, sz)
                f.write(json.dumps(r) + "\n"); f.flush()
                print(seed, task, kind, round(r["acc"], 3), f"{r['train_s']:.0f}s", flush=True)


def analyse():
    rows = []
    for s in PRE["seeds"]:
        p = ROOT / "results" / f"geometry_rows_{s}.jsonl"
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

    def A(task, kind, f="acc"):
        v = [r[f] for r in rows if r["task"] == task and r["model"] == kind and f in r]
        return mean(v) if v else float("nan")

    def SD(task, kind):
        v = [r["acc"] for r in rows if r["task"] == task and r["model"] == kind]
        return stdev(v) if len(v) > 1 else 0.0

    T1 = all(A(t, "R") >= A(t, "Cf") - 0.05 for t in ("recall60", "recall120"))
    T2 = all(A("recall60", k, "acc_amplitude") >= A("recall60", k) - 0.05 and
             A("recall60", k) - A("recall60", k, "acc_phase") >= 0.50 for k in ("Cf", "R"))
    T4 = (A("recall60", "Hq", "acc_global") >= A("recall60", "Hq") - 0.05 and
          A("recall60", "Cf", "acc_global") <= A("recall60", "Cf") - 0.20)
    T5 = A("recall60", "N") >= A("recall60", "Cf") - 0.05
    crit = {"T1_not_oscillation": T1, "T2_direction_not_amplitude": T2,
            "T4_relational_robustness_is_readout": T4, "T5_amplitude_unnecessary": T5}
    crit["rev13_canonical"] = all(crit.values())
    table = {t: {k: {"acc": round(A(t, k), 3), "sd": round(SD(t, k), 3),
                     **{iv: round(A(t, k, f"acc_{iv}"), 3) for iv in INTERVENTIONS if k in COMPLEX}}
                 for k in KINDS} for t in PRE["tasks"]}
    h2 = {t: {"best_geometric": max(GEOMETRIC, key=lambda k: A(t, k)),
              "best_geometric_acc": round(max(A(t, k) for k in GEOMETRIC), 3),
              "best_conventional": max(CONVENTIONAL, key=lambda k: A(t, k)),
              "best_conventional_acc": round(max(A(t, k) for k in CONVENTIONAL), 3)} for t in PRE["tasks"]}
    diag = {t: {k: {d: round(A(t, k, d), 3) for d in ("energy", "eff_dim", "coherence")} for k in COMPLEX}
            for t in PRE["tasks"]}
    h = hashlib.sha256()
    for p in sorted([ROOT / "osc" / n for n in ("models.py", "models_full.py", "controls.py", "tasks.py", "tasks_geo.py")]
                    + [Path(__file__), ROOT / "experiments" / "preregistration_geometry.json"]):
        h.update(p.read_bytes())
    summ = {"code_hash": h.hexdigest(), "n_rows": len(rows), "criteria": crit, "table": table, "h2": h2,
            "diagnostics": diag, "sizes": sizes()}
    (ROOT / "results" / "geometry_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({"criteria": crit, "h2": h2}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyse"])
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    run(a.seed) if a.cmd == "run" else analyse()
