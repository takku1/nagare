"""Task interference in jointly trained checkpoints (review item 4). [DEV] seeds 100-102.

For each unified checkpoint: per-parameter-group cosine between the loss gradients of the task families
(reselection vs composition pairs vs single operators), and the learned gate's mean opening at each event of each
task family (gate timing conflict). Measurement only.

    py experiments/interference.py [glob]     -> results/interference.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdm.core import build_core  # noqa: E402
from rdm.tasks import OP0, OUT, QUERY, SUITE, VOCAB, bindperm1, bindperm2  # noqa: E402

GROUPS = {"medium": ("W", "a", "b", "lam_raw", "eta_raw"), "embed": ("E",), "decoder": ("out.weight", "out.bias"),
          "nowkey": ("now_c", "now_beta_raw", "now_rate_raw", "now_eta_raw"), "gate": ("ng_v", "ng_u", "ng_c")}
FAMILIES = {"reselect": lambda n, g: SUITE["reselectDmix"][0](n, g)[:2],
            "pairs": lambda n, g: bindperm2(n, 2, g, False)[:2],
            "single": lambda n, g: bindperm1(n, 2, g)[:2]}


def grads(m, fam, seed, n=256, reps=4):
    g = torch.Generator().manual_seed(seed)
    acc = {k: torch.zeros_like(p) for k, p in m.named_parameters()}
    for _ in range(reps):
        x, y = FAMILIES[fam](n, g)
        m.zero_grad()
        torch.nn.functional.cross_entropy(m(x), y).backward()
        for k, p in m.named_parameters():
            if p.grad is not None:
                acc[k] += p.grad
    return acc


def cos(ga, gb, names):
    a = torch.cat([ga[k].flatten() for k in names if k in ga]); b = torch.cat([gb[k].flatten() for k in names if k in gb])
    return float(a @ b / (a.norm() * b.norm()).clamp_min(1e-12))


def gate_events(m, fam, seed, n=512):
    """Mean gate value at: the 2 steps after QUERY+1, the step after op_a, the step after op_b, and elsewhere."""
    rec = []
    orig = m.gate
    m.gate = lambda *a, **k: (lambda g: (rec.append(g[:, 0].detach()), g)[1])(orig(*a, **k))
    x, _ = FAMILIES[fam](n, torch.Generator().manual_seed(seed + 1))
    with torch.no_grad():
        m(x)
    m.gate = orig
    G = torch.stack(rec, 1)[:, : x.shape[1]]                       # (B, T)
    t = torch.arange(x.shape[1])[None].expand_as(x)
    pq = (x == QUERY).float().argmax(1, keepdim=True)
    isop = (x >= OP0) & (x < OP0 + 4)
    ops = torch.where(isop, t, -1).topk(2, 1).values               # last op first
    masks = {"after_query": (t >= pq + 1) & (t <= pq + 3)}
    two = isop.sum(1) >= 2
    if two.any():
        masks["after_op_a"] = (t == ops[:, 1:2]) & two[:, None]
    if isop.any():
        masks["at_last_op"] = t == ops[:, 0:1]
    anym = torch.zeros_like(x, dtype=torch.bool)
    for v in masks.values():
        anym |= v
    masks["elsewhere"] = ~anym
    return {k: float(G[v].mean()) for k, v in masks.items() if v.any()}


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else "*_singleT_*.pt"
    out = (ROOT / "results" / "interference.jsonl").open("a")
    for f in sorted((ROOT / "results" / "ckpt" / "unified").glob(pat)):
        parts = f.stem.split("_")
        arm, s = parts[0], int(parts[-1])
        m = build_core(arm, VOCAB, OUT, 64)
        m.load_state_dict(torch.load(f)); m.eval()
        G = {fam: grads(m, fam, 90_000 + s) for fam in FAMILIES}
        names = dict(m.named_parameters())
        row = dict(ckpt=f.name, arm=arm, seed=s)
        for a, b in (("reselect", "pairs"), ("reselect", "single"), ("pairs", "single")):
            for grp, keys in list(GROUPS.items()) + [("all", tuple(names))]:
                ks = [k for k in keys if k in names]
                if ks:
                    row[f"cos_{a}_{b}_{grp}"] = round(cos(G[a], G[b], ks), 3)
        for fam in FAMILIES:
            row[f"gate_{fam}"] = {k: round(v, 3) for k, v in gate_events(m, fam, s).items()}
        out.write(json.dumps(row) + "\n"); out.flush()
        print(f.name, {k: v for k, v in row.items() if k.endswith("_all") or k.startswith("gate_")})


if __name__ == "__main__":
    main()
