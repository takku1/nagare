"""Sprint 3 mechanism probes on the distract16 checkpoints (A2, A3s). [DEV, oracle diagnostics]

    py experiments/probes/mechanism_s3.py --arms A2,A3s --seeds 100,101,102

1. Counterfactual swap of the post-retrieval increments. Episodes A and B are identical except for the value of the
   queried pair. S(op) = Lambda^k S(RET) + I, where I is everything written after retrieval (I = S_intact(op) -
   S_writes_off(op), exact because retention is a fixed per-unit factor). At the operator, A runs with
   S_A(op) - I_A + I_B. If answers follow B's value, the held value is carried by the post-retrieval writes alone.
2. Row-space alignment: cosine between the top right singular vector of I (per episode) and z just after retrieval,
   against a shuffled-episode baseline.
3. A local "recall fraction" signal per step, q_t = |S z|^2 / (|d|^2 + |(W+S) z|^2) on live edges: how much of each
   unit's drive comes from the plastic synapses. Candidate local relevance input for holding writes (theory §4.3).
Writes results/s3_mechanism.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from rdm.medium import build  # noqa: E402
from rdm.tasks import OUT, VOCAB  # noqa: E402
from diag_maintenance import RET, episodes  # noqa: E402

D = 16
OP = RET + D


def paired(n, seed):
    g = torch.Generator().manual_seed(50_000 + seed)
    xa, ya, va = episodes(n, D, g)
    # queried pair position: key token at index 5 equals keys[q]; values at 1 and 3
    q = (xa[:, 2] == xa[:, 5]).long()                 # 0 -> first pair, 1 -> second pair
    vpos = 1 + 2 * q
    other = xa[torch.arange(n), 3 - 2 * q]             # the non-queried value
    vb = torch.empty_like(va)
    for i in range(n):                                  # a value not used in the episode
        pool = [v for v in range(8) if v != int(va[i]) and v != int(other[i])]
        vb[i] = pool[torch.randint(len(pool), (1,), generator=g).item()]
    xb = xa.clone()
    xb[torch.arange(n), vpos] = vb
    o = (xa[:, OP] - xa[:, OP].min()).long()            # op offset is recoverable from y
    yb = (ya - va + vb) % 8
    return xa, ya, va, xb, yb, vb


@torch.no_grad()
def run(m, x, capture=(), write_off_after_ret=False, replace=None, zero_z_at_op=False):
    """Run with optional capture of states before steps in `capture`; replace = {t: S} overrides S before step t."""
    caps = {}
    def hook(t, st):
        z, S, mm, ab = st
        ctrl = {}
        if write_off_after_ret and t >= RET:
            ctrl["write"] = False
        if replace is not None and t in replace:
            S = replace[t]
        if zero_z_at_op and t == OP:
            z = torch.zeros_like(z)
        if t in capture:
            caps[t] = (z.clone(), S.clone())
        return (z, S, mm, ab), ctrl
    y = m(x, hook=hook)
    return y.argmax(1), caps


def swap_rows(m, arm, seed, n=1000):
    xa, ya, va, xb, yb, vb = paired(n, seed)
    rows = []
    pa, ca = run(m, xa, capture=(RET + 1, OP))
    pb, cb = run(m, xb, capture=(RET + 1, OP))
    _, ca0 = run(m, xa, capture=(OP,), write_off_after_ret=True)
    _, cb0 = run(m, xb, capture=(OP,), write_off_after_ret=True)
    Ia = ca[OP][1] - ca0[OP][1]
    Ib = cb[OP][1] - cb0[OP][1]
    base = ca0[OP][1]
    for name, S_op, zz in [("intact_A", ca[OP][1], False), ("identity", base + Ia, False),
                           ("swap_I", base + Ib, False), ("swap_I_zero_z", base + Ib, True),
                           ("no_I", base, False), ("full_S_from_B", cb[OP][1], True)]:
        p, _ = run(m, xa, write_off_after_ret=True, replace={OP: S_op}, zero_z_at_op=zz) if name != "intact_A" else (pa, None)
        rows.append(dict(arm=arm, seed=seed, test="swap", cond=name,
                         follow_A=float(p.eq(ya).float().mean()), follow_B=float(p.eq(yb).float().mean())))
    # row-space alignment of I_A with retrieved z
    live = m.A > 0
    zr = ca[RET + 1][0]
    cos, cos_sh = [], []
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(7))
    for i in range(min(n, 300)):
        Ii = Ia[i] * live
        _, s, vh = torch.linalg.svd(Ii)
        v1 = vh[0]
        cos.append(abs(float(v1 @ zr[i] / (zr[i].norm() + 1e-9))))
        cos_sh.append(abs(float(v1 @ zr[perm[i]] / (zr[perm[i]].norm() + 1e-9))))
    rows.append(dict(arm=arm, seed=seed, test="rowspace", cos=sum(cos) / len(cos), cos_shuffled=sum(cos_sh) / len(cos_sh),
                     I_norm=float(Ia.flatten(1).norm(dim=1).mean()), S_norm=float(ca[OP][1].flatten(1).norm(dim=1).mean())))
    return rows


@torch.no_grad()
def recall_fraction(m, arm, seed, n=500):
    g = torch.Generator().manual_seed(60_000 + seed)
    x, _, _ = episodes(n, D, g)
    A = m.A
    out = []
    def hook(t, st):
        z, S, mm, ab = st
        if t < x.shape[1]:
            d = m.E[x[:, t]]
            sz = torch.einsum("bij,bj->bi", S * A, z)
            wz = torch.einsum("ij,bj->bi", m.W * A, z)
            q = sz.pow(2).sum(1) / (d.pow(2).sum(1) + (sz + wz).pow(2).sum(1) + 1e-9)
            out.append(float(q.mean()))
        return st, {}
    m(x, hook=hook)
    return [dict(arm=arm, seed=seed, test="recall_fraction", t=t, q=v) for t, v in enumerate(out)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A2,A3s")
    ap.add_argument("--seeds", default="100,101,102")
    a = ap.parse_args()
    out = ROOT / "results" / "s3_mechanism.jsonl"
    for arm in a.arms.split(","):
        for seed in map(int, a.seeds.split(",")):
            m = build(arm, VOCAB, OUT, 64)
            m.load_state_dict(torch.load(ROOT / "results" / "ckpt" / f"{arm}_distract16_{seed}.pt"))
            m.eval()
            rows = swap_rows(m, arm, seed) + recall_fraction(m, arm, seed)
            with out.open("a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            for r in rows:
                if r["test"] != "recall_fraction":
                    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
