"""Rev13.1 confirmation run (preregistration_geo2.json).

  py experiments/geometry2.py run --seed S    -> results/geo2_rows_S.jsonl (resumable)
  py experiments/geometry2.py analyse         -> results/geo2_summary.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import torch  # noqa: E402
import geometry as G  # noqa: E402
from osc import controls as Ct, models as M, tasks_geo as TG  # noqa: E402

PRE = json.loads((ROOT / "experiments" / "preregistration_geo2.json").read_text())
G.PRE = {**G.PRE, **{k: PRE[k] for k in ("steps", "batch", "lr", "clip", "eval_n")}}
KINDS = list(PRE["models"])
G.COMPLEX = ("Cf", "Hq", "GX", "GXnb", "GXnu", "GX0")
CONV = ("A", "IRNN", "ORNN", "LRU")


def sizes():
    target = M.n_params(M.build("C", TG.VOCAB, TG.OUT, 48, G.CFG))
    out = {}
    for k in KINDS:
        out[k], n = (48, target) if k == "Cf" else Ct.matched_size(k, TG.VOCAB, TG.OUT, target, G.CFG)
        assert abs(n - target) / target <= 0.15, (k, n)
    return out


def run(seed):
    torch.set_num_threads(4)
    out = ROOT / "results" / f"geo2_rows_{seed}.jsonl"
    have = set()
    if out.exists():
        have = {(r["task"], r["model"]) for r in map(json.loads, filter(str.strip, out.read_text().splitlines()))}
    sz = sizes()
    with out.open("a") as f:
        for task in PRE["tasks"]:
            for kind in KINDS:
                if (task, kind) not in have:
                    r = G.one(task, kind, seed, sz)
                    f.write(json.dumps(r) + "\n"); f.flush()
                    print(seed, task, kind, round(r["acc"], 3), f"{r['train_s']:.0f}s", flush=True)


def analyse():
    rows = [json.loads(l) for s in PRE["seeds"]
            for l in (ROOT / "results" / f"geo2_rows_{s}.jsonl").read_text().splitlines() if l.strip()]

    def A(t, k, f="acc"):
        v = [r[f] for r in rows if r["task"] == t and r["model"] == k and f in r]
        return mean(v) if v else float("nan")

    C1 = all(A(t, "GX") >= 0.99 for t in PRE["tasks"])
    C2 = A("binding4", "GX") >= max(A("binding4", k) for k in CONV) + 0.10
    C3 = A("binding4", "GX") - A("binding4", "GXnb") >= 0.30 and A("transform20", "GX") - A("transform20", "GXnu") >= 0.30
    C4 = (A("binding4", "GX") - A("binding4", "GX", "acc_phase") >= 0.30 and
          A("binding4", "GX") - A("binding4", "GX", "acc_amplitude") <= 0.05)
    crit = {"C1_perfect": C1, "C2_beats_conventional_on_binding": C2, "C3_mechanism_is_causal": C3, "C4_geometric": C4}
    crit["rev13_1_canonical"] = all(crit.values())
    table = {t: {k: {"acc": round(A(t, k), 3),
                     "sd": round(stdev([r["acc"] for r in rows if r["task"] == t and r["model"] == k]), 3),
                     "seeds": [round(r["acc"], 3) for r in rows if r["task"] == t and r["model"] == k],
                     **{iv: round(A(t, k, f"acc_{iv}"), 3) for iv in ("phase", "amplitude", "global") if k in G.COMPLEX}}
                 for k in KINDS} for t in PRE["tasks"]}
    h = hashlib.sha256()
    for p in [ROOT / "osc" / n for n in ("geo2.py", "controls.py", "models.py", "models_full.py", "tasks.py", "tasks_geo.py")] + \
             [Path(__file__), ROOT / "experiments" / "geometry.py", ROOT / "experiments" / "preregistration_geo2.json"]:
        h.update(p.read_bytes())
    summ = {"code_hash": h.hexdigest(), "n_rows": len(rows), "criteria": crit, "table": table, "sizes": sizes()}
    (ROOT / "results" / "geo2_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(crit, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "analyse"]); ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    run(a.seed) if a.cmd == "run" else analyse()
