"""Sprint 3b: the experiments the 2026-12-10 review asked for. [DEV] seeds 100-102, exploratory, never evidence.

    py experiments/sprint3b.py --jobs selection,holding,reselect,compose,frozen,relevance,basin,gdn --worker 0/4
Each (job, arm, seed) trains once and runs its probes; rows -> results/s3b_<job>.jsonl; checkpoints -> results/ckpt/s3b/.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdm import probes  # noqa: E402
from rdm.baselines import build_baseline  # noqa: E402
from rdm.medium import build  # noqa: E402
from rdm.tasks import OUT, SUITE, VOCAB, hold  # noqa: E402

SEEDS = (100, 101, 102)
PS = (2, 3, 4, 6, 8)


def p_selection(m, s):
    r = probes.outcomes(m, s, Ps=PS, Ds=(0, 16)) + probes.tag_margin(m, s)
    for P in PS:
        r += probes.pointer_swap(m, s, P=P)
    return r + probes.latent(m, s) + probes.pathway(m, s)


def p_holding(m, s):
    r = probes.outcomes(m, s, Ps=(2, 3, 4), Ds=(0, 16)) + probes.latent(m, s, settle=(0, 8, 40, 120))
    for D in (16, 64):        # matched elapsed steps: distractors vs input-free steps vs a mix
        for kinds in (("blank", "value"), ("null",), ("blank", "value", "null")):
            g = torch.Generator().manual_seed(60_000 + D + s)
            x, y, _ = hold(1000, 2, D, g, kinds)
            r.append(dict(probe="matched_duration", D=D, fill="+".join(kinds), acc=probes.accuracy(m, x, y)))
    return r + probes.pointer_swap(m, s, P=2) + probes.pathway(m, s)


def p_reselect(m, s):
    return probes.reselect_probe(m, s) + probes.outcomes(m, s, Ps=(2, 3, 4), Ds=(16,)) + probes.pointer_swap(m, s, P=2)


def p_compose(m, s):
    r = []
    for held in (False, True):
        x, y, _ = SUITE["bindperm"][int(held)](1000, torch.Generator().manual_seed(65_000 + s + held))
        r.append(dict(probe="bindperm", held_out=held, acc=probes.accuracy(m, x, y)))
    return r


def p_frozen(m, s, task):
    r = []
    if task.startswith("distract"):
        r += probes.pointer_swap(m, s, P=2) + probes.outcomes(m, s, Ps=(2, 3, 4), Ds=(16,))
    return r


def p_relevance(m, s):
    return probes.pointer_swap(m, s, P=2) + probes.outcomes(m, s, Ps=(2, 3, 4), Ds=(16,)) + probes.pathway(m, s)


def p_basin(m, s):
    return probes.basin(m, s, P=4)


def p_dfo(m, s):
    """Selection, reselection, pointer, plus causal clamps on communication: G = 1 for the whole episode, and (D2)
    edge state frozen from the second QUERY of a reselection episode (does the switch need the gates to move?)."""
    from rdm.tasks import reselect, compose_distract
    r = probes.reselect_probe(m, s) + probes.outcomes(m, s, Ps=(2, 3, 4), Ds=(16,)) + probes.pointer_swap(m, s, P=2)
    if m.comm == "none":
        return r
    for P in (2, 3, 4):
        g = torch.Generator().manual_seed(40_000 + 100 * P + s)
        x, y, _ = reselect(1000, P, 16, g)
        t2 = 2 * P + 2 + 8
        xd, yd, _ = compose_distract(1000, P, 16, torch.Generator().manual_seed(50_000 + P + s))
        for mode, hook in (("learned", None),
                           ("G=1", lambda t, st: (st, dict(gate_fix="one"))),
                           ("freeze_r_after_q2", lambda t, st: (st, dict(gate_fix="freeze") if t >= t2 else {}))):
            with torch.no_grad():
                acc_r = float(m(x, hook=hook).argmax(1).eq(y).float().mean())
                acc_d = float(m(xd, hook=hook if mode != "freeze_r_after_q2" else None).argmax(1).eq(yd).float().mean())
            r.append(dict(probe="gate_clamp", P=P, mode=mode, reselect=acc_r, distract=acc_d))
    return r


def p_bindg(m, s):
    r = []
    for held in (False, True):
        x, y, _ = SUITE["bindpermg"][int(held)](1000, torch.Generator().manual_seed(65_000 + s + held))
        r.append(dict(probe="bindpermg", held_out=held, acc=probes.accuracy(m, x, y)))
    return r


JOBS = {   # job -> list of (arm, task, steps, lr, probe_fn)
    # DFO compatibility track + RDM-02 topology (theory §9.1, nagare-dfo-v0.2): A2 rows come from "selection"/"reselect"
    "dfo": [(a, t, 1500, 3e-3, p_dfo) for a in ("D0g", "D1A", "D2A", "P0", "P2") for t in ("distractPmix", "reselectmix")],
    # composition with the corrected window protocol (4 input-free steps before the operators)
    "bindfix": [(a, "bindpermg", 1500, 3e-3, p_bindg) for a in ("A2", "A2Nr", "A2G")],
    "selection": [(a, "distractPmix", 1500, 3e-3, p_selection) for a in ("A2", "A3s")],
    "holding": [(a, "holdmix", 1500, 3e-3, p_holding) for a in ("A2", "A3s")],
    "reselect": [(a, "reselectmix", 1500, 3e-3, p_reselect) for a in ("A2", "A3s")],
    "compose": [(a, "bindperm", 1500, 3e-3, p_compose) for a in ("A2", "A3s")],
    "frozen": [("A2-frozen", t, 1500, 3e-3, (lambda m, s, t=t: p_frozen(m, s, t))) for t in ("bg4", "distract16")],
    "relevance": [(a, "distract16", 1500, 3e-3, p_relevance)
                  for a in ("A3d", "A3sF", "A2T", "A2Tdir", "A2Tanti", "A2Trand", "A2Tshift")],
    "nowbind": [(a, t, 1500, 3e-3, fn) for a in ("A2N", "A2Nl")
                for t, fn in (("distractPmix", lambda m, s: probes.outcomes(m, s, Ps=PS, Ds=(16,)) + probes.pointer_swap(m, s, P=2)),
                              ("reselectmix", p_reselect), ("bindperm", p_compose))],
    "nowshift": [("A2Nshift", t, 1500, 3e-3, fn)
                 for t, fn in (("distractPmix", lambda m, s: probes.outcomes(m, s, Ps=PS, Ds=(16,)) + probes.pointer_swap(m, s, P=2)),
                               ("bindperm", p_compose))],
    "nowreselect": [("A2N", "reselectmix", 1500, 3e-3, p_reselect)],      # rerun: oracle window now marks every QUERY
    "nowread": [(a, t, 1500, 3e-3, fn) for a in ("A2Nr", "A2Nrl", "A2Nrshift")
                for t, fn in (("distractPmix", lambda m, s: probes.outcomes(m, s, Ps=PS, Ds=(16,)) + probes.pointer_swap(m, s, P=2)),
                              ("reselectmix", p_reselect), ("bindperm", p_compose))],
    # review 4: gated sample-and-hold (one gate opens the write and closes the read); A2Gshift is its timing control
    "nowgate": [(a, t, 1500, 3e-3, fn) for a in ("A2G", "A2Gshift", "A2Gl")
                for t, fn in (("distractPmix", lambda m, s: probes.outcomes(m, s, Ps=PS, Ds=(16,)) + probes.pointer_swap(m, s, P=2)),
                              ("reselectmix", p_reselect), ("bindperm", p_compose))],
    "basin": [(a, "bg4", 1500, 3e-3, p_basin) for a in ("A2",)] + [("A2lin", "bg4", 1500, 3e-3, p_basin)],
    "gdn": [("GDN", "distract16", st, lr, lambda m, s: []) for lr in (1e-3, 3e-3, 1e-2) for st in (1500, 6000)],
    # one GDN layer cannot carry "which key was queried" to the operator step (its conv sees 4 tokens and its only
    # state is one key-value memory written by every token), so a 2-layer GDN is the fair baseline
    "gdn2": [("GDN2", "distract16", st, lr, lambda m, s: []) for lr in (1e-3, 3e-3) for st in (1500, 6000)],
}


def make(arm):
    if arm in ("GRU", "GDN"):
        return build_baseline(arm, VOCAB, OUT)
    if arm == "GDN2":
        return build_baseline("GDN", VOCAB, OUT, layers=2)
    if arm == "A2lin":
        return build("A2", VOCAB, OUT, 64, linear=True)
    return build(arm, VOCAB, OUT, 64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=",".join(JOBS))
    ap.add_argument("--worker", default="0/1")
    a = ap.parse_args()
    wi, wk = map(int, a.worker.split("/"))
    units = [(j, *spec, s) for j in a.jobs.split(",") for spec in JOBS[j] for s in SEEDS]
    (ROOT / "results" / "ckpt" / "s3b").mkdir(parents=True, exist_ok=True)
    for i, (job, arm, task, steps, lr, fn, seed) in enumerate(units):
        if i % wk != wi:
            continue
        t0 = time.time()
        m = make(arm)
        tr = probes.train(m, task, steps, seed, lr=lr)
        m.eval()
        tag = f"{arm}_{task}_{steps}_{lr:g}_{seed}"
        torch.save(m.state_dict(), ROOT / "results" / "ckpt" / "s3b" / f"{tag}.pt")
        rows = [dict(probe="train", **tr, acc=probes.eval_task(m, task, seed))] + fn(m, seed)
        with (ROOT / "results" / f"s3b_{job}.jsonl").open("a") as f:
            for r in rows:
                f.write(json.dumps(dict(job=job, arm=arm, task=task, steps=steps, lr=lr, seed=seed, **r)) + "\n")
        print(f"[{wi}] {job:9s} {arm:9s} {task:12s} {steps} {lr:g} s{seed}  acc {rows[0]['acc']:.3f}  {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
