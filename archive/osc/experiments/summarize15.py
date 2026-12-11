"""Summarize rev15 development rows (rev15 §21.3) under the §12 selection rule.

For each (task, model, seed, size): pick the LR with the best validation score; report that row's evaluation
numbers. Prints markdown tables: per-seed values, and min-max across seeds.

  py experiments/summarize15.py [--files dev15_gate,dev15_ctl_a,...] [--metric acc|pc]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(names):
    rows = []
    for n in names:
        p = ROOT / "results" / f"{n}.jsonl"
        if p.exists():
            rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return rows


def select(rows):
    best = {}
    for r in rows:
        k = (r["task"], r["model"], r["seed"], r["size"])
        if k not in best or r["val_best"] > best[k]["val_best"]:
            best[k] = r
    return best


def value(r, metric):
    if metric == "pc":
        return next((v for k, v in r["accs"].items() if k.endswith("_pc")), r["acc"])
    return r["acc"]


def table(best, metric, by_size=False):
    cell = defaultdict(dict)
    for (task, model, seed, size), r in best.items():
        col = f"{model}@{size}" if by_size else model
        cell[(task, col)][seed] = (value(r, metric), r["lr"])
    tasks = sorted({t for t, _ in cell})
    cols = sorted({c for _, c in cell})
    out = ["| task | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for t in tasks:
        vals = []
        for c in cols:
            d = cell.get((t, c))
            if not d:
                vals.append("—")
                continue
            xs = [d[s][0] for s in sorted(d)]
            lrs = sorted({d[s][1] for s in d})
            rng = f"{min(xs):.3f}" if len(xs) == 1 else f"{min(xs):.3f}–{max(xs):.3f}"
            vals.append(f"{rng} (n={len(xs)}{', lr ' + '/'.join(f'{l:g}' for l in lrs) if len(lrs) > 0 else ''})")
        out.append(f"| {t} | " + " | ".join(vals) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="dev15_gate,dev15_gate2,dev15_ctl_a,dev15_ctl_b,dev15_abl,dev15_gen,dev15_multi,dev15_cap")
    ap.add_argument("--metric", default="acc")
    ap.add_argument("--by-size", action="store_true")
    a = ap.parse_args()
    for f in a.files.split(","):
        rows = load([f])
        if not rows:
            continue
        print(f"\n### {f} ({len(rows)} rows)\n")
        print(table(select(rows), a.metric, a.by_size or f == "dev15_cap"))
        if f == "dev15_multi":
            for r in sorted(rows, key=lambda r: (r["model"], r["seed"])):
                print(r["model"], r["seed"], {k: round(v, 3) for k, v in r["accs"].items()})
        if f in ("dev15_gate", "dev15_gate2", "dev15_abl", "dev15_gen"):
            keys = ["gate_key", "gate_op", "gate_val", "gate_query", "gate_slope", "qdrift_op", "q_abs_final"]
            agg = defaultdict(list)
            for r in rows:
                agg[(r["task"], r["model"])].append(r)
            print("\n| task | model | " + " | ".join(keys) + " |\n" + "|---" * (len(keys) + 2) + "|")
            for (t, m), rs in sorted(agg.items()):
                vals = []
                for k in keys:
                    xs = [r[k] for r in rs if k in r]
                    vals.append(f"{sum(xs) / len(xs):.3f}" if xs else "—")
                print(f"| {t} | {m} | " + " | ".join(vals) + " |")
