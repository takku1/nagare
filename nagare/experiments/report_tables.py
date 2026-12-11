"""Markdown tables for docs/current/Nagare-Core-Report.md from the result files. Prints to stdout.
    py experiments/report_tables.py > ../docs/current/_core_tables.md
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def load(name):
    p = R / name
    return [json.loads(l) for l in p.open()] if p.exists() else []


def f2(v):
    return "—" if v is None or v != v else f"{v:.2f}"


def suite():
    rows = load("suite_dev.jsonl")
    print("### Suite (dev), per seed\n")
    print("| arm | seed | sel P=2/3/4/6/8 (ph1) | resel P=2 c/s ph1 | resel P=2/3/4 c/s ph2 | presence new / old-stale ph2 | comp in / held | gates G1–G4 |")
    print("|---|---|---|---|---|---|---|---|")
    by = defaultdict(list)
    for r in rows:
        by[(r["arm"], r["seed"])].append(r)
    for (arm, s), rs in sorted(by.items()):
        sel = {r["P"]: r["selection"] for r in rs if r["probe"] == "outcomes" and r["phase"] == 1}
        rs1 = {r["P"]: r for r in rs if r["probe"] == "reselect" and r["phase"] == 1}
        rs2 = {r["P"]: r for r in rs if r["probe"] == "reselect" and r["phase"] == 2}
        pr = [r for r in rs if r["probe"] == "presence" and r["phase"] == 2]
        comp = {r["held_out"]: r["acc"] for r in rs if r["probe"] == "composition"}
        sm = [r for r in rs if r["probe"] == "summary"][0]
        gates = "".join("✓" if sm[g] else "✗" for g in ("G1_selection", "G2_presence", "G3_reselection", "G4_composition"))
        print(f"| {arm} | {s} | {'/'.join(f2(sel[P]) for P in (2, 3, 4, 6, 8))} | {f2(rs1[2]['correct'])}/{f2(rs1[2]['stale'])} | "
              f"{' '.join(f2(rs2[P]['correct']) + '/' + f2(rs2[P]['stale']) for P in (2, 3, 4))} | "
              f"{f2(pr[0]['tp_new_correct']) + ' / ' + f2(pr[0]['tp_old_stale']) if pr else '—'} | "
              f"{f2(comp[False])} / {f2(comp[True])} | {gates} |")
    comp = [r for r in rows if r["probe"] == "compute"]
    if comp:
        print("\n| arm | effective params | state floats/seq | FLOPs/step | ms/step (B=64) |\n|---|---|---|---|---|")
        seen = set()
        for r in comp:
            if r["arm"] in seen:
                continue
            seen.add(r["arm"])
            print(f"| {r['arm']} | {r['eff_params']} | {r['state_reals']} | {r['flops_per_step']:.0f} | {r['wall_ms_per_step_b64']:.2f} |")


def schedules():
    rows = load("nooracle.jsonl")
    print("\n### Training schedule controls (medium.py arms; phase 1 = 2,500 distractPmix steps, phase 2 = 2,000 reselectmix)\n")
    print("| arm | schedule | seed | phase | sel P=2/3/4/6/8 | resel P=2 c/s | resel P=3 c/s | presence new / old-stale |")
    print("|---|---|---|---|---|---|---|---|")
    by = defaultdict(list)
    for r in rows:
        by[(r["arm"], r.get("schedule", "fade"), r["seed"], r["phase"])].append(r)
    for (arm, sch, s, ph), rs in sorted(by.items()):
        sel = {r["P"]: r["selection"] for r in rs if r["probe"] == "outcomes"}
        rsl = {r["P"]: r for r in rs if r["probe"] == "reselect"}
        pr = [r for r in rs if r["probe"] == "presence"][0]
        print(f"| {arm} | {sch} | {s} | {ph} | {'/'.join(f2(sel.get(P)) for P in (2, 3, 4, 6, 8))} | "
              f"{f2(rsl[2]['correct'])}/{f2(rsl[2]['stale'])} | {f2(rsl[3]['correct'])}/{f2(rsl[3]['stale'])} | "
              f"{f2(pr['tp_new_correct'])} / {f2(pr['tp_old_stale'])} |")


def capdelay():
    rows = load("report_probes.jsonl")
    print("\n### Capacity × delay (selection, phase-2 checkpoints; trained P ≤ 4, D = 16)\n")
    print("| arm | schedule | seed | parity max abs dy | D=0 P=2/3/4/6/8 | D=16 | D=64 | resel P=2 c/s D=16 | D=64 |")
    print("|---|---|---|---|---|---|---|---|---|")
    by = defaultdict(list)
    for r in rows:
        if "seed" in r:
            by[(r["arm"], r["schedule"], r["seed"])].append(r)
    for (arm, sch, s), rs in by.items():
        par = [r for r in rs if r["probe"] == "parity_trained"][0]["max_abs_dy"]
        sel = {(r["P"], r["D"]): r["selection"] for r in rs if r["probe"] == "outcomes"}
        rsl = {(r["P"], r["D"]): r for r in rs if r["probe"] == "reselect"}
        cells = [" / ".join(f2(sel[(P, D)]) for P in (2, 3, 4, 6, 8)) for D in (0, 16, 64)]
        print(f"| {arm} | {sch} | {s} | {par:.1e} | {cells[0]} | {cells[1]} | {cells[2]} | "
              f"{f2(rsl[(2, 16)]['correct'])}/{f2(rsl[(2, 16)]['stale'])} | {f2(rsl[(2, 64)]['correct'])}/{f2(rsl[(2, 64)]['stale'])} |")
    for r in rows:
        if r["probe"] == "memory":
            print(f"\n- **{r['impl']}:** synapses {r['synapse_bytes_per_seq']} B per sequence; autograd saved activations "
                  f"{r['saved_activation_bytes'] / 2**20:.1f} MiB per training step (B = {r['batch']}, T = {r['seq_len']})")


def compose():
    rows = load("compose.jsonl")
    print("\n### Composition with error classes (bindperm2g: 4 NULL between operators; bindpermg: operators adjacent)\n")
    print("| arm | teacher | seed | task | split | correct | stale intermediate | skipped first | wrong order | original | other |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['arm']} | {r['teacher']} | {r['seed']} | {r['task']} | {'held' if r['held_out'] else 'in'} | "
              + " | ".join(f2(r[k]) for k in ("correct", "stale_intermediate", "skipped_first", "wrong_order", "original", "other")) + " |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    suite(); schedules(); capdelay(); compose()
