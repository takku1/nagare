"""Nagare test suite, rebuilt for the core design (theory §4.4, §9 functional ladder; rdm/core.py, rdm/protocol.py).

    py experiments/suite.py smoke                       # plumbing: every default arm, tiny budget (~3 min)
    py experiments/suite.py dev [--arms N0,N1,A2G,...]  # seeds 100-102, full budget; exploratory, never evidence
    py experiments/suite.py confirm --prereg F          # 10 fresh seeds; refuses to run without a preregistration
                                                        # file that names the current code hash

Per (arm, seed):
    track S (selection -> release), one model:
        phase 1  distractPmix (oracle-faded gate for learned-gate arms)   probes: selection P = 2..8, reselect, presence
        phase 2  reselectmix fine-tune, no oracle                         probes: the same
    track C (composition), a fresh model trained on bindpermg           probe: in-distribution vs held-out operator pairs
    compute (FLOPs, wall-clock, state size)
Gates (functional ladder order; the thresholds are development targets, not preregistered claims):
    G1 selection     phase 1   selection P=2 >= 0.85 and P=4 >= 0.60
    G2 presence      phase 2   transplanting the new item's slot gives >= 0.80 correct
    G3 reselection   phase 2   P=2 correct >= 0.80 and stale <= 0.10
    G4 composition   track C   held-out >= 0.50 (open for every arm so far)
No oracle reaches any evaluation: learned-gate arms are evaluated with now_fade = None, and oracle-gate arms
(N1o, A2G, A2Nr) are ceilings, never results. Rows go to results/suite_<mode>.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdm import probes, protocol  # noqa: E402
from rdm.baselines import build_baseline  # noqa: E402
from rdm.core import CORE_ARMS, build_core  # noqa: E402
from rdm.medium import ARMS as MEDIUM_ARMS, build  # noqa: E402
from rdm.tasks import OUT, VOCAB  # noqa: E402

DEFAULT_ARMS = ["N0", "N1", "N1u"]
ORACLE_ARMS = {"N1o", "A2G", "A2Nr", "A2N", "A2T", "A3sF"}
NO_SLOT = {"N0", "N0b", "GRU", "GDN"}
MODES = {
    "smoke": dict(seeds=[100], st1=60, st2=40, stc=60, n_eval=200),
    "dev": dict(seeds=[100, 101, 102], st1=2500, st2=2000, stc=1500, n_eval=1000),
    "confirm": dict(seeds=list(range(200, 210)), st1=2500, st2=2000, stc=1500, n_eval=2000),
}
GATES = {
    "G1_selection": lambda r: r["sel_P2_ph1"] >= 0.85 and r["sel_P4_ph1"] >= 0.60,
    "G2_presence": lambda r: r["presence_new_ph2"] >= 0.80,
    "G3_reselection": lambda r: r["resel_correct_P2_ph2"] >= 0.80 and r["resel_stale_P2_ph2"] <= 0.10,
    "G4_composition": lambda r: r["comp_held"] >= 0.50,
}
CODE_FILES = ("rdm/core.py", "rdm/medium.py", "rdm/protocol.py", "rdm/probes.py", "rdm/tasks.py", "experiments/suite.py")


def make(arm):
    if arm in CORE_ARMS:
        return build_core(arm, VOCAB, OUT, 64)
    if arm in ("GRU", "GDN"):
        return build_baseline(arm, VOCAB, OUT)
    assert arm.removesuffix("-frozen") in MEDIUM_ARMS, f"unknown arm {arm}"
    return build(arm, VOCAB, OUT, 64)


def evaluate(m, seed, n, phase):
    m.eval()
    if hasattr(m, "now_fade"):
        m.now_fade = None                         # no oracle at evaluation
    rows = probes.outcomes(m, seed, n=n, Ps=(2, 3, 4, 6, 8), Ds=(16,)) + probes.reselect_probe(m, seed, n=n)
    if hasattr(m, "slot"):
        rows += probes.presence(m, seed, n=n)
    return [dict(phase=phase, **r) for r in rows]


def run_one(arm, seed, cfg):
    torch.manual_seed(seed)          # initial weights are part of the seed (they were unseeded before 2026-12-11)
    m = make(arm)
    rows = [dict(probe="train", phase=1, **protocol.phase1(m, seed, cfg["st1"], schedule=cfg.get("schedule", "linear")))] + evaluate(m, seed, cfg["n_eval"], 1)
    rows += [dict(probe="train", phase=2, **protocol.phase2(m, seed, cfg["st2"]))] + evaluate(m, seed, cfg["n_eval"], 2)
    if hasattr(m, "effective_params"):
        rows += probes.compute(m, "distract16")
    if hasattr(m, "stability"):
        rows.append(dict(probe="stability", **m.stability()))
    torch.manual_seed(seed + 1)
    mc = make(arm)
    rows.append(dict(probe="train", phase="C", **probes.train(mc, "bindpermg", cfg["stc"], seed)))
    mc.eval()
    return rows + probes.composition(mc, seed, n=cfg["n_eval"])


def summarize(rows):
    """Flatten one (arm, seed)'s rows into the gate metrics."""
    s = {}
    for r in rows:
        ph = r.get("phase")
        if r["probe"] == "outcomes":
            s[f"sel_P{r['P']}_ph{ph}"] = r["selection"]
        elif r["probe"] == "reselect":
            s[f"resel_correct_P{r['P']}_ph{ph}"] = r["correct"]
            s[f"resel_stale_P{r['P']}_ph{ph}"] = r["stale"]
        elif r["probe"] == "presence":
            s[f"presence_new_ph{ph}"] = r["tp_new_correct"]
        elif r["probe"] == "composition":
            s["comp_held" if r["held_out"] else "comp_in"] = r["acc"]
    s.setdefault("presence_new_ph2", float("nan"))
    for g, f in GATES.items():
        try:
            s[g] = bool(f(s))
        except (KeyError, TypeError):
            s[g] = False
    return s


def checks(arm, rows):
    """Smoke invariants: every probe ran and every number is finite (presence is NaN only without a now-key)."""
    bad = []
    for r in rows:
        if r["probe"] == "train" and not (r["loss_last"] == r["loss_last"] and r["loss_last"] < 1e3):
            bad.append(f"{arm}: non-finite loss in phase {r['phase']}")
        for k, v in r.items():
            if isinstance(v, float) and v != v and not (r["probe"] == "presence" and arm in NO_SLOT | {"A2"}):
                bad.append(f"{arm}: NaN in {r['probe']}.{k}")
    bad += [f"{arm}: eta outside the contraction range" for r in rows if r["probe"] == "stability" and not r["contracts"]]
    want = {"train", "outcomes", "reselect", "composition"} | (set() if arm in NO_SLOT else {"presence"})
    missing = want - {r["probe"] for r in rows}
    if missing:
        bad.append(f"{arm}: probes missing {sorted(missing)}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=list(MODES))
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--seeds", default=None, help="comma list; overrides the mode's seeds (dev only)")
    ap.add_argument("--prereg", default=None)
    ap.add_argument("--schedule", default="linear", choices=("linear", "abrupt", "none"), help="phase-1 teacher (dev only)")
    ap.add_argument("--out", default=None, help="results file stem (default suite_<mode>)")
    a = ap.parse_args()
    cfg = dict(MODES[a.mode])
    if a.seeds:
        assert a.mode == "dev", "--seeds only in dev mode"
        cfg["seeds"] = [int(s) for s in a.seeds.split(",")]
    if a.schedule != "linear":
        assert a.mode == "dev", "--schedule only in dev mode"
        cfg["schedule"] = a.schedule
    code_hash = hashlib.sha256(b"".join((ROOT / f).read_bytes() for f in CODE_FILES)).hexdigest()[:12]
    if a.mode == "confirm":
        sys.exit("suite.py confirm runs the superseded separate-track schedule. Confirmation uses the frozen joint "
                 "protocol: NAGARE_HELD=conf NAGARE_PREREG=<file> py experiments/unified.py <arm> <seed> singleT 2500 6000")
        if not a.prereg or not Path(a.prereg).exists():
            sys.exit("confirm mode needs --prereg <file> naming the code hash, thresholds and analysis (theory §8.2)")
        if code_hash not in Path(a.prereg).read_text(encoding="utf-8"):
            sys.exit(f"preregistration does not name the current code hash {code_hash}")
    out = ROOT / "results" / f"{a.out or 'suite_' + a.mode}.jsonl"
    if a.mode == "smoke":
        out.unlink(missing_ok=True)
    failures, table = [], defaultdict(list)
    for arm in a.arms.split(","):
        for seed in cfg["seeds"]:
            t0 = time.time()
            try:
                rows = run_one(arm, seed, cfg)
            except Exception as e:  # report and continue: list every broken arm
                failures.append(f"{arm}: crashed: {e!r}")
                traceback.print_exc()
                continue
            s = summarize(rows)
            table[arm].append(s)
            with out.open("a") as f:
                for r in rows:
                    f.write(json.dumps(dict(mode=a.mode, code=code_hash, arm=arm, seed=seed, schedule=cfg.get("schedule", "linear"),
                                            oracle_arm=arm in ORACLE_ARMS, **r)) + "\n")
                f.write(json.dumps(dict(mode=a.mode, code=code_hash, arm=arm, seed=seed, probe="summary", **s)) + "\n")
            if a.mode == "smoke":
                failures += checks(arm, rows)
            print(f"{arm:6s} s{seed}  sel {s.get('sel_P2_ph1', 0):.2f}/{s.get('sel_P4_ph1', 0):.2f}  "
                  f"resel {s.get('resel_correct_P2_ph2', 0):.2f}/{s.get('resel_stale_P2_ph2', 0):.2f}  "
                  f"pres {s['presence_new_ph2']:.2f}  comp {s.get('comp_in', 0):.2f}/{s.get('comp_held', 0):.2f}  "
                  f"gates {''.join('1' if s[g] else '0' for g in GATES)}  {time.time() - t0:.0f}s", flush=True)
    print("\narm     seeds  " + "  ".join(GATES))
    for arm, ss in table.items():
        tag = " (oracle ceiling)" if arm in ORACLE_ARMS else ""
        print(f"{arm:6s}  {len(ss):4d}   " + "  ".join(f"{sum(s[g] for s in ss)}/{len(ss)}".center(len(g)) for g in GATES) + tag)
    if a.mode == "smoke":
        print("\nSMOKE", "PASS" if not failures else "FAIL")
        for f in failures:
            print("  -", f)
        sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
