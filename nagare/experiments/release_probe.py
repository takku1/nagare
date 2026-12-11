"""Where does N1's release residue come from? [DEV] Sprint 4 A2Gl fade checkpoints loaded into the core (N1).
Per seed, on reselection P = 2, D = 16:
  gate g_t at every step (mean over trials), split into the two write windows and the rest
  slot composition after the second window: h - Wc = a h_old + b h_new (least squares per trial, pooled)
  stale rate when a is high vs low (does residue in the slot predict stale answers?)
    py experiments/release_probe.py  -> results/release_probe.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdm.core import build_core  # noqa: E402
from rdm.tasks import OUT, VOCAB, reselect  # noqa: E402

P, D, n = 2, 16, 1000


def run(m, x, cap_t):
    gates, slots = [], {}

    def hook(t, st):
        if t < x.shape[1]:
            d = m.E[x[:, t].clamp(max=m.E.shape[0] - 1)] * (x[:, t] < m.E.shape[0]).unsqueeze(1).float()
            gates.append(m.gate(st[0], d, None)[:, 0])
        if t in cap_t:
            slots[t] = m.slot(st[1]) - m.mv(torch.zeros_like(st[1]), m.now_c)
        return st, {}
    with torch.no_grad():
        p = m(x, hook=hook).argmax(1)
    return p, torch.stack(gates, 1), slots


def main():
    rows = []
    for s in (100, 101, 102):
        sd = torch.load(ROOT / "results" / "ckpt" / "s4" / f"A2Gl_fade_2500_resel_2000_{s}.pt", map_location="cpu")
        m = build_core("N1", VOCAB, OUT, 64).load_medium(sd).eval()
        g = torch.Generator().manual_seed(40_000 + 100 * P + s)
        x, y, _ = reselect(n, P, D, g)
        ar = torch.arange(n)
        t1, t2, k = 2 * P, 2 * P + 2 + D // 2, m.tag_k
        keys, vals = x[:, 0:2 * P:2], x[:, 1:2 * P:2]
        qa = (keys == x[:, 2 * P + 1][:, None]).float().argmax(1)
        stale = (vals[ar, qa] + x[:, -1] - 18) % 8
        t_end = t2 + 2 + k
        p, G, sl = run(m, x, {t1 + 2 + k, t_end})
        tail = x[:, t2:]
        x_new = torch.cat([x[:, :2 * P], tail], 1)
        x_old = x[:, :2 * P + 2 + D // 2]
        _, _, sn = run(m, x_new, {2 * P + 2 + k})
        _, _, so = run(m, x_old, {2 * P + 2 + k})
        hn, ho, h = sn[2 * P + 2 + k], so[2 * P + 2 + k], sl[t_end]
        A = torch.stack([ho, hn], -1)                                  # (n, N, 2)
        coef = torch.linalg.lstsq(A, h.unsqueeze(-1)).solution.squeeze(-1)   # (n, 2): a, b
        a, b = coef[:, 0], coef[:, 1]
        st = p.eq(stale) & ~p.eq(y)
        hi = a > a.median()
        w1 = G[:, t1 + 2:t1 + 2 + k].mean(); w2 = G[:, t2 + 2:t2 + 2 + k].mean()
        mask = torch.ones(G.shape[1], dtype=torch.bool); mask[t1 + 2:t1 + 2 + k] = False; mask[t2 + 2:t2 + 2 + k] = False
        r = dict(seed=s, rho=float(torch.sigmoid(m.now_rate_raw)), gate_win1=float(w1), gate_win2=float(w2),
                 gate_outside=float(G[:, mask].mean()), gate_max_t=int(G.mean(0).argmax()),
                 gate_profile=[round(float(v), 3) for v in G.mean(0)],
                 slot_a_old=float(a.mean()), slot_b_new=float(b.mean()),
                 stale=float(st.float().mean()), stale_hi_a=float(st[hi].float().mean()), stale_lo_a=float(st[~hi].float().mean()),
                 correct=float(p.eq(y).float().mean()), t_win1=t1 + 2, t_win2=t2 + 2)
        rows.append(r)
        print(s, {k_: v for k_, v in r.items() if k_ != "gate_profile"}, flush=True)
        print("   gate profile", r["gate_profile"], flush=True)
    with (ROOT / "results" / "release_probe.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
