"""Sprint 2: why is retrieved content not maintained? Oracle diagnostics on trained distract16 checkpoints.

    py experiments/diag_maintenance.py --arms A2,A3s --seeds 100,101,102

Episode layout (training format): pairs(0-3) QUERY(4) key(5) distractors(6..5+D) op(6+D) think(7+D).
The key enters activity at step 5; the value is retrieved through W+S at step 6 and is in z from step 7.
Interventions use the known query time: they are diagnostics, never mechanisms. [DEV]
Writes results/sprint2_diag.jsonl (one row per arm, seed, condition, D) and sprint2_probe.jsonl (per step).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdm.medium import build  # noqa: E402
from rdm.tasks import OUT, VOCAB, _col, _pairs  # noqa: E402
from rdm.tasks_base import BLANK, OP0, QUERY  # noqa: E402

RET = 6          # first step at which the retrieved value can be written / held


def episodes(n, D, g, kind="mixed", requery=False):
    x0, keys, vals = _pairs(n, 2, g)
    ar = torch.arange(n)
    q = torch.randint(0, 2, (n,), generator=g)
    o = torch.randint(0, 4, (n,), generator=g)
    if kind == "blank":
        d = torch.full((n, D), BLANK)
    elif kind == "value":
        d = torch.randint(0, 8, (n, D), generator=g)
    else:
        d = torch.where(torch.rand(n, D, generator=g) < 0.5, torch.full((n, D), BLANK),
                        torch.randint(0, 8, (n, D), generator=g))
    if requery and D >= 2:
        d[:, -2], d[:, -1] = QUERY, keys[ar, q]
    x = torch.cat([x0, torch.full((n, 1), QUERY), _col(keys[ar, q]), d, _col(OP0 + o)], 1)
    return x, (vals[ar, q] + o) % 8, vals[ar, q]


def make_hook(cond, D, gen=None):
    op_t = RET + D
    def hook(t, st):
        z, S, m, ab = st
        ctrl = {}
        if cond == "C2_write_off_after_ret" and t >= RET:
            ctrl["write"] = False
        if cond == "C3_write_decay_off_after_ret" and t >= RET:
            ctrl = {"write": False, "decay": False}
        if cond == "C4_write_off_think" and t > op_t:
            ctrl["write"] = False
        if cond == "C5_reset_z_before_op" and t == op_t:
            z = torch.zeros_like(z)
        if cond == "C5b_noise_z_before_op" and t == op_t:
            z = z + 0.5 * torch.randn(z.shape, generator=gen)
        if cond == "C6_reset_S_after_ret" and t == RET + 1:
            S = torch.zeros_like(S)
        return (z, S, m, ab), ctrl
    return hook


CONDS = ["C0_intact", "C2_write_off_after_ret", "C3_write_decay_off_after_ret", "C4_write_off_think",
         "C5_reset_z_before_op", "C5b_noise_z_before_op", "C6_reset_S_after_ret", "C7_requery"]


@torch.no_grad()
def accuracy(m, cond, D, kind, seed, n=1000):
    g = torch.Generator().manual_seed(20_000 + seed)
    x, y, _ = episodes(n, D, g, kind, requery=(cond == "C7_requery"))
    hook = None if cond in ("C0_intact", "C7_requery") else make_hook(cond, D, torch.Generator().manual_seed(1))
    return float(m(x, hook=hook).argmax(1).eq(y).float().mean())


def fit_probe(Xtr, ytr, Xte, yte, steps=300):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    W = torch.zeros(Xtr.shape[1], 8, requires_grad=True)
    b = torch.zeros(8, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    for _ in range(steps):
        loss = F.cross_entropy(Xtr @ W + b, ytr) + 1e-3 * W.pow(2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return float((Xte @ W + b).argmax(1).eq(yte).float().mean())


def collect(m, x, cond, D):
    """States before each step t (i.e. after step t-1) for t = 1..T+think, plus write/eps traces."""
    live = m.A > 0
    Z, SL = [], []
    inner = None if cond == "C0_intact" else make_hook(cond, D, torch.Generator().manual_seed(1))
    def hook(t, st):
        if inner is not None:
            st, ctrl = inner(t, st)
        else:
            ctrl = {}
        Z.append(st[0].clone()); SL.append(st[1][:, live].clone())
        return st, ctrl
    m.record = True
    with torch.no_grad():
        m(x, hook=hook)
    tr = m.trace
    m.record = False
    return Z, SL, tr


def probes(m, arm, seed, D, cond):
    g1, g2 = torch.Generator().manual_seed(30_000 + seed), torch.Generator().manual_seed(40_000 + seed)
    xtr, _, vtr = episodes(2000, D, g1)
    xte, _, vte = episodes(1000, D, g2)
    Ztr, Str, _ = collect(m, xtr, cond, D)
    Zte, Ste, tr = collect(m, xte, cond, D)
    rows = []
    for t in range(1, len(Ztr)):
        rows.append(dict(arm=arm, seed=seed, D=D, cond=cond, t=t,
                         z_dec=fit_probe(Ztr[t], vtr, Zte[t], vte),
                         S_dec=fit_probe(Str[t], vtr, Ste[t], vte),
                         write=float(tr[t - 1]["write"].mean()), eps2=float(tr[t - 1]["eps"].pow(2).mean()),
                         decay=float(tr[t - 1]["decay_loss"].mean()), z_norm=float(Zte[t].norm(dim=1).mean()),
                         sat=float((Zte[t].abs() > 0.95).float().mean())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A2,A3s")
    ap.add_argument("--seeds", default="100,101,102")
    ap.add_argument("--Ds", default="0,1,4,8,16,32,64")
    ap.add_argument("--probe_seeds", default="100")
    a = ap.parse_args()
    out, pout = ROOT / "results" / "sprint2_diag.jsonl", ROOT / "results" / "sprint2_probe.jsonl"
    done, pdone = set(), set()                         # resume: skip rows already written
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line); done.add((r["arm"], r["seed"], r["D"], r["cond"], r["kind"]))
    if pout.exists():
        for line in pout.read_text().splitlines():
            if line.strip():
                r = json.loads(line); pdone.add((r["arm"], r["seed"], r["cond"]))
    for arm in a.arms.split(","):
        for seed in map(int, a.seeds.split(",")):
            m = build(arm, VOCAB, OUT, 64)
            m.load_state_dict(torch.load(ROOT / "results" / "ckpt" / f"{arm}_distract16_{seed}.pt"))
            m.eval()
            for D in map(int, a.Ds.split(",")):
                for cond in CONDS:
                    if cond == "C7_requery" and D < 2:
                        continue
                    for kind in (("mixed", "blank", "value") if D == 16 else ("mixed",)):
                        if (arm, seed, D, cond, kind) in done:
                            continue
                        r = dict(arm=arm, seed=seed, D=D, cond=cond, kind=kind, acc=accuracy(m, cond, D, kind, seed))
                        print(json.dumps(r), flush=True)
                        with out.open("a") as f:
                            f.write(json.dumps(r) + "\n")
            if str(seed) in a.probe_seeds.split(","):
                for cond in ("C0_intact", "C2_write_off_after_ret", "C3_write_decay_off_after_ret"):
                    if (arm, seed, cond) in pdone:
                        continue
                    for r in probes(m, arm, seed, 16, cond):
                        with pout.open("a") as f:
                            f.write(json.dumps(r) + "\n")
                print("probes done", arm, seed, flush=True)


if __name__ == "__main__":
    main()
