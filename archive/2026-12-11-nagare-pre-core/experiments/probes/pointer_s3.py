"""Does the post-retrieval write I carry the queried KEY (a pointer) rather than the value? [DEV, oracle]

Episode A and episode C share the same two pairs and distractors but query different keys. At the operator, A runs
with S_A(op) - I_A + I_C. Pointer hypothesis: answers follow C's queried value (the other pair in A's own S).
Value hypothesis: answers follow neither consistently. Also: z-only swap (z_C at op into A, S untouched).
    py experiments/probes/pointer_s3.py --arms A2,A3s --seeds 100,101,102   -> results/s3_pointer.jsonl
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "experiments" / "probes"))
from rdm.medium import build  # noqa: E402
from rdm.tasks import OUT, VOCAB  # noqa: E402
from diag_maintenance import RET, episodes  # noqa: E402
from mechanism_s3 import run, D, OP  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", default="A2,A3s"); ap.add_argument("--seeds", default="100,101,102")
    a = ap.parse_args(); out = ROOT / "results" / "s3_pointer.jsonl"; n = 1000
    for arm in a.arms.split(","):
        for seed in map(int, a.seeds.split(",")):
            m = build(arm, VOCAB, OUT, 64); m.eval()
            m.load_state_dict(torch.load(ROOT / "results" / "ckpt" / f"{arm}_distract16_{seed}.pt"))
            g = torch.Generator().manual_seed(70_000 + seed)
            xa, ya, va = episodes(n, D, g)
            q = (xa[:, 2] == xa[:, 5]).long()
            ar = torch.arange(n)
            xc = xa.clone(); xc[:, 5] = xa[ar, 2 * (1 - q)]           # query the other key
            vc = xa[ar, 1 + 2 * (1 - q)]
            yc = (ya - va + vc) % 8
            _, ca = run(m, xa, capture=(OP,)); _, cc = run(m, xc, capture=(OP,))
            _, ca0 = run(m, xa, capture=(OP,), write_off_after_ret=True); _, cc0 = run(m, xc, capture=(OP,), write_off_after_ret=True)
            Ia, Ic = ca[OP][1] - ca0[OP][1], cc[OP][1] - cc0[OP][1]
            conds = {"identity": ca0[OP][1] + Ia, "swap_I_from_C": ca0[OP][1] + Ic, "no_I": ca0[OP][1]}
            for name, S in conds.items():
                p, _ = run(m, xa, write_off_after_ret=True, replace={OP: S})
                r = dict(arm=arm, seed=seed, cond=name, follow_A=float(p.eq(ya).float().mean()), follow_C=float(p.eq(yc).float().mean()))
                print(json.dumps(r), flush=True); out.open("a").write(json.dumps(r) + "\n")
            # z-only swap at op: does fast activity carry the pointer?
            zc = cc[OP][0]
            def hook(t, st, zc=zc):
                z, S, mm, ab = st
                return ((zc if t == OP else z), S, mm, ab), {}
            p = m(xa, hook=hook).argmax(1)
            r = dict(arm=arm, seed=seed, cond="swap_z_from_C", follow_A=float(p.eq(ya).float().mean()), follow_C=float(p.eq(yc).float().mean()))
            print(json.dumps(r), flush=True); out.open("a").write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
