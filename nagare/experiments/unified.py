"""One checkpoint, every capability (Core report §5). [DEV] seeds 100-102.

Phase 1  distractPDmix (P 2-4, D in {0, 4, 16, 32}), oracle-faded gate (learned-gate arms).
Phase 2  fine-tune on a mixture, learned gate only:  60% reselectDmix (reselection / distraction, D incl. 0)
         + 40% composition, either two-operator trials only ("pairs") or half single-operator trials ("single").
Probes on the final checkpoint: selection P 2-8 x D 0/16/64, reselection D 0/16, presence, composition with
error classes (bindperm2g in / held), intermediate transplant.

    py experiments/unified.py N1 100 single     -> results/unified.jsonl, results/ckpt/unified/
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdm import probes, protocol  # noqa: E402
from rdm.baselines import build_baseline  # noqa: E402
from rdm.core import Nagare, build_core  # noqa: E402
from rdm.medium import Medium  # noqa: E402
from rdm.tasks import OP0, OUT, SUITE, VOCAB, bindperm2, compose_errors, composemix  # noqa: E402
from rdm.tasks import HELD, HELD_CONF  # noqa: E402
CONFIRM_FILES = ("rdm/core.py", "rdm/medium.py", "rdm/tasks.py", "rdm/tasks_base.py", "rdm/probes.py",
                 "rdm/protocol.py", "rdm/baselines.py", "experiments/unified.py")


def make(arm, units, deg):
    """Nagare arms by name; baselines as GRU:H or GDN:d:dk:layers (matched sizes, report Â§8)."""
    if arm.startswith("GRU:"):
        return build_baseline("GRU", VOCAB + 1, OUT, hidden=int(arm.split(":")[1]))
    if arm.startswith("GDN:"):
        d, dk, L = (int(v) for v in arm.split(":")[1:])
        return build_baseline("GDN", VOCAB + 1, OUT, d=d, dk=dk, layers=L, mlp=128)
    return build_core(arm, VOCAB, OUT, units, degree=deg)   # baselines get VOCAB + 1: tasks pad with token VOCAB


def mixture(kind):
    def fn(n, g):
        if bool(torch.rand(1, generator=g) < 0.6):
            x, y, _ = SUITE["reselectDmix"][0](n, g)
            return x, y, 0
        return composemix(n, g) if kind == "single" else bindperm2(n, 2, g, False)
    return fn


def mixture2(kind):
    """50% reselectDmix + 50% composition (single + pairs for "single")."""
    def fn(n, g):
        if bool(torch.rand(1, generator=g) < 0.5):
            x, y, _ = SUITE["reselectDmix"][0](n, g)
            return x, y, 0
        return composemix(n, g) if kind == "single" else bindperm2(n, 2, g, False)
    return fn


def mixture3():
    """Joint from scratch: 1/3 distractPDmix, 1/3 reselectDmix, 1/3 composemix."""
    def fn(n, g):
        u = float(torch.rand(1, generator=g))
        if u < 1 / 3:
            x, y, _ = SUITE["distractPDmix"][0](n, g)
            return x, y, 0
        if u < 2 / 3:
            x, y, _ = SUITE["reselectDmix"][0](n, g)
            return x, y, 0
        return composemix(n, g)
    return fn


def teacher(x, k):
    """Training-only window: k steps from 2 after every QUERY, plus k steps from 1 after the first of two operators
    (the recommit point of a two-operator trial)."""
    w = Medium.oracle_window(x, k)
    isop = (x >= OP0) & (x < OP0 + 4)
    two = isop.sum(1) >= 2
    t = torch.arange(x.shape[1])[None].expand_as(x)
    pa = torch.where(isop, t, -1).topk(2, 1).values[:, 1:2]
    wa = ((t >= pa + 1) & (t < pa + 1 + k)).float() * two[:, None].float()
    return torch.maximum(w, wa)


def train_on(m, fn, steps, seed, lr, teach=False, ramp=0.6, every=0, probe=None):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    m.train(); m.now_fade = None
    for i in range(steps):
        x, y, _ = fn(64, g)
        hook = None
        if teach and protocol.learned_gate(m):
            m.now_fade = min(1.0, i / (ramp * steps))
            w, T = teacher(x, m.tag_k), x.shape[1]
            hook = lambda t, st, w=w, T=T: (st, {"rel": w[:, t] if t < T else torch.zeros(w.shape[0])})
        loss = torch.nn.functional.cross_entropy(m(x, hook=hook) if hook is not None else m(x), y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if every and (i + 1) % every == 0:      # measurement only; never used to pick a checkpoint
            m.now_fade = None; m.eval(); probe(i + 1); m.train()
    m.now_fade = None


def main():
    arm, s, kind = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    st1 = int(sys.argv[4]) if len(sys.argv) > 4 else 2500
    st2 = int(sys.argv[5]) if len(sys.argv) > 5 else 4000
    ck = ROOT / "results" / "ckpt" / "unified"; ck.mkdir(parents=True, exist_ok=True)
    # Confirmation guard: seeds >= 200 are confirmatory. They run only with the reserved operator split, a
    # preregistration file (NAGARE_PREREG) naming the current code hash, and the frozen schedule (singleT, 2500, 6000).
    code_hash = hashlib.sha256(b"".join((ROOT / f).read_bytes() for f in CONFIRM_FILES)).hexdigest()[:12]
    split = "conf" if HELD == HELD_CONF else "dev"
    if s >= 200:
        if os.environ.get("NAGARE_HELD") != "conf" or split != "conf":
            sys.exit("confirmatory seed: set NAGARE_HELD=conf (reserved operator split)")
        pre = os.environ.get("NAGARE_PREREG")
        if not pre or not Path(pre).exists() or code_hash not in Path(pre).read_text(encoding="utf-8"):
            sys.exit(f"confirmatory seed: NAGARE_PREREG must name a preregistration that contains code hash {code_hash}")
        if kind not in ("singleT", "noteach") or (len(sys.argv) > 5 and sys.argv[4:6]) != ["2500", "6000"]:
            sys.exit("confirmatory seed: the frozen protocol is singleT or noteach with 2500 6000")
    t0 = time.time()
    torch.manual_seed(s)             # initial weights are part of the seed (unseeded before 2026-12-11)
    units = int(os.environ.get("NAGARE_UNITS", "64"))     # capacity sweep; tag "_N{units}" when not 64
    tag = "" if units == 64 else f"_N{units}"
    deg = int(os.environ.get("NAGARE_DEGREE", "8"))      # in-degree sweep; tag "_d{deg}" when not 8
    tag += "" if deg == 8 else f"_d{deg}"
    m = make(arm, units, deg)
    # kinds: single/pairs (+T: taught phase 2); jointT: no phase 1, one joint phase from scratch over all three
    # families with the teacher (st1 + st2 steps); cfT: phase 1 is composition (composemix, taught), then singleT.
    if kind == "jointT":
        train_on(m, mixture3(), st1 + st2, s, 3e-3, teach=True)
    elif kind == "noteach":             # no gate supervision anywhere: phase 1 plain distraction, phase 2 untaught mix
        train_on(m, lambda n, g: SUITE["distractPDmix"][0](n, g)[:2] + (0,), st1, s, 3e-3)
    elif kind in ("cfT", "cfjT", "cfdT"):  # composition first; cfdT then adds the standard faded distraction phase
        train_on(m, composemix, st1, s, 3e-3, teach=True)
        if kind == "cfdT":
            protocol.train_fade(m, "distractPDmix", st1, s + 3)
    elif protocol.learned_gate(m):
        protocol.train_fade(m, "distractPDmix", st1, s)
    else:
        probes.train(m, "distractPDmix", st1, s)
    trace = len(sys.argv) > 6 and sys.argv[6] == "trace"

    def probe(step):
        cp = {}
        for held in (False, True):
            x, y, _ = SUITE["bindperm2g"][int(held)](500, torch.Generator().manual_seed(77_000 + s + 10 * held))
            with torch.no_grad():
                cp[held] = float((m(x).argmax(1) == y).float().mean())
        rs = probes.reselect_probe(m, s, Ps=(2,), D=16)[0]
        with (ROOT / "results" / "unified_trace.jsonl").open("a") as f:
            f.write(json.dumps(dict(arm=arm, mix=kind, seed=s, step=step, comp_in=cp[False], comp_held=cp[True],
                                    resel_correct=rs["correct"], resel_stale=rs["stale"])) + "\n")

    teach = kind.endswith("T")
    base = "single" if kind in ("cfT", "cfdT") else kind.removesuffix("T")
    if kind == "jointT":
        pass
    elif kind == "noteach":
        train_on(m, mixture2("single"), st2, s + 7, 2e-3)
    elif kind == "cfjT":                  # then all three families jointly, taught
        train_on(m, mixture3(), st2, s + 7, 2e-3, teach=True)
    elif teach:
        train_on(m, mixture2(base), st2, s + 7, 2e-3, teach=True, every=1000 if trace else 0, probe=probe)
    else:
        train_on(m, mixture(base), st2, s + 7, 1e-3)
    torch.save(m.state_dict(), ck / f"{arm.replace(':', '-')}{tag}_{kind}_{st2}_{s}.pt")
    m.eval(); m.now_fade = None
    rows = []
    ne = 2000 if s >= 200 else 1000          # confirmation: 2,000 evaluation trials per measure
    for D in (0, 16, 64):
        rows += probes.outcomes(m, s, n=ne, Ps=(2, 3, 4, 6, 8), Ds=(D,))
    for D in (0, 16):
        rows += probes.reselect_probe(m, s, n=ne, Ps=(2, 3, 4), D=D)
    if hasattr(m, "slot") and m.now != "none":
        rows += probes.presence(m, s, n=ne)
    for held in (False, True):
        x, y, _ = SUITE["bindperm2g"][int(held)](ne, torch.Generator().manual_seed(66_000 + s + 10 * held))
        with torch.no_grad():
            p = m(x).argmax(1)
        rows.append(dict(probe="compose", held_out=held, **compose_errors(x, p)))
    if isinstance(m, Nagare):
        rows += probes.intermediate_transplant(m, s)
    with (ROOT / "results" / "unified.jsonl").open("a") as f:
        for r in rows:
            f.write(json.dumps(dict(arm=arm + tag, mix=kind, seed=s, st1=st1, st2=st2, split=split, code=code_hash,
                                    **r)) + "\n")
    sel = {(r["P"], r["D"]): r["selection"] for r in rows if r["probe"] == "outcomes"}
    rs = {(r["P"], r["D"]): r for r in rows if r["probe"] == "reselect"}
    cp = {r["held_out"]: r["correct"] for r in rows if r["probe"] == "compose"}
    pr = [r for r in rows if r["probe"] == "presence"]
    tr = ([r for r in rows if r["probe"] == "intermediate_transplant" and r["carrier"] == "full"]
          or [dict(diff_heldcross_follow_donor=float("nan"))])[0]
    print(f"{arm}{tag} {kind} s{s} sel D0 {sel[(2, 0)]:.2f}/{sel[(4, 0)]:.2f} D16 {sel[(2, 16)]:.2f}/{sel[(4, 16)]:.2f} "
          f"D64 {sel[(2, 64)]:.2f} | resel D16 {rs[(2, 16)]['correct']:.2f}/{rs[(2, 16)]['stale']:.2f} D0 "
          f"{rs[(2, 0)]['correct']:.2f}/{rs[(2, 0)]['stale']:.2f} | pres {pr[0]['tp_new_correct'] if pr else float('nan'):.2f} | "
          f"comp {cp[False]:.2f}/{cp[True]:.2f} | mid-swap heldcross {tr['diff_heldcross_follow_donor']:.2f} "
          f"| {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
