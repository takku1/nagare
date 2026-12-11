"""Is the post-retrieval pointer positional or association-specific? [DEV, oracle]
Donor episode E has entirely different pairs but queries the same position (first/second pair) as A.
Positional pointer -> I_E restores A's answer. Association-specific (strengthens the queried k->v) -> I_E ~ no_I.
    py experiments/probes/pointer_kind_s3.py   -> results/s3_pointer_kind.jsonl
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "experiments" / "probes"))
from rdm.medium import build  # noqa: E402
from rdm.tasks import OUT, VOCAB  # noqa: E402
from diag_maintenance import episodes  # noqa: E402
from mechanism_s3 import run, D, OP  # noqa: E402

out = ROOT / "results" / "s3_pointer_kind.jsonl"; n = 1000
for seed in (100, 101, 102):
    m = build("A2", VOCAB, OUT, 64); m.eval()
    m.load_state_dict(torch.load(ROOT / "results" / "ckpt" / f"A2_distract16_{seed}.pt"))
    xa, ya, va = episodes(n, D, torch.Generator().manual_seed(80_000 + seed))
    xe, _, _ = episodes(4 * n, D, torch.Generator().manual_seed(90_000 + seed))
    qa = (xa[:, 2] == xa[:, 5]).long(); qe = (xe[:, 2] == xe[:, 5]).long()
    # pick donors with the same queried position
    idx = torch.cat([torch.nonzero(qe == k).flatten()[: int((qa == k).sum())] for k in (0, 1)])
    order = torch.cat([torch.nonzero(qa == k).flatten() for k in (0, 1)])
    xe_m = torch.empty_like(xa); xe_m[order] = xe[idx]
    ar = torch.arange(n); vo = xa[ar, 3 - 2 * qa]; yo = (ya - va + vo) % 8
    _, ca = run(m, xa, capture=(OP,)); _, ce = run(m, xe_m, capture=(OP,))
    _, ca0 = run(m, xa, capture=(OP,), write_off_after_ret=True); _, ce0 = run(m, xe_m, capture=(OP,), write_off_after_ret=True)
    Ia, Ie = ca[OP][1] - ca0[OP][1], ce[OP][1] - ce0[OP][1]
    for name, S in {"identity": ca0[OP][1] + Ia, "swap_I_same_position_other_pairs": ca0[OP][1] + Ie, "no_I": ca0[OP][1]}.items():
        p, _ = run(m, xa, write_off_after_ret=True, replace={OP: S})
        r = dict(arm="A2", seed=seed, cond=name, follow_A=float(p.eq(ya).float().mean()), follow_other=float(p.eq(yo).float().mean()))
        print(json.dumps(r), flush=True); out.open("a").write(json.dumps(r) + "\n")
