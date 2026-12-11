"""Decompose each post-retrieval write onto the queried vs the competing stored association. [DEV]
Association j's footprint A_j = S after its value step (+1 lag step) minus S before its key step (decay-corrected).
Per step t >= RET: inc_t = S_{t+1} - lambda*S_t (the write alone); report <inc_t, A_q>/|A_q|, <inc_t, A_o>/|A_o|,
and the cumulative projections, for A2 and A3s, 3 seeds, D = 16.  -> results/s3_tag_decomp.jsonl
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments"), str(ROOT / "experiments" / "probes")]
from rdm.medium import build  # noqa: E402
from rdm.tasks import OUT, VOCAB  # noqa: E402
from diag_maintenance import RET, episodes  # noqa: E402
from mechanism_s3 import D, OP  # noqa: E402

out = ROOT / "results" / "s3_tag_decomp.jsonl"; out.unlink(missing_ok=True)
for arm in ("A2", "A3s"):
    for seed in (100, 101, 102):
        m = build(arm, VOCAB, OUT, 64); m.eval()
        m.load_state_dict(torch.load(ROOT / "results" / "ckpt" / f"{arm}_distract16_{seed}.pt"))
        lam = torch.sigmoid(m.lam_raw).detach()[None, :, None]
        x, _, _ = episodes(1000, D, torch.Generator().manual_seed(123 + seed))
        q = (x[:, 2] == x[:, 5]).long()
        Ss = {}
        def hook(t, st):
            Ss[t] = st[1].clone(); return st, {}
        with torch.no_grad():
            m(x, hook=hook)
        T = max(Ss)
        def foot(j):   # pair j: key at 2j, value at 2j+1; include one lag step
            a, b = 2 * j, 2 * j + 3
            return Ss[b] - lam ** (b - a) * Ss[a]
        F = torch.stack([foot(0), foot(1)], 1)                      # B,2,N,N
        ar = torch.arange(len(x))
        Aq, Ao = F[ar, q], F[ar, 1 - q]
        nq, no = Aq.flatten(1).norm(dim=1), Ao.flatten(1).norm(dim=1)
        cq = co = 0.0
        for t in range(RET, min(OP + 1, T)):
            inc = Ss[t + 1] - lam * Ss[t]
            pq = float(((inc * Aq).flatten(1).sum(1) / nq).mean()); po = float(((inc * Ao).flatten(1).sum(1) / no).mean())
            tot = float(inc.flatten(1).norm(dim=1).mean()); cq += pq; co += po
            r = dict(arm=arm, seed=seed, t=t, proj_q=pq, proj_o=po, inc_norm=tot, cum_q=cq, cum_o=co)
            out.open("a").write(json.dumps(r) + "\n")
        print(arm, seed, "cum_q", round(cq, 3), "cum_o", round(co, 3), flush=True)
