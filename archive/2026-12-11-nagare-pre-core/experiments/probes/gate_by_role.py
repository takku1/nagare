"""Probe: where does the A3 write gate open on distract(D)? Mean per-unit write rate by token role. [DEV]"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rdm.medium import build  # noqa: E402
from rdm.tasks import OUT, VOCAB, compose_distract  # noqa: E402

arm, steps = sys.argv[1], int(sys.argv[2])
torch.manual_seed(100); g = torch.Generator().manual_seed(100)
m = build(arm, VOCAB, OUT, 64); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
for _ in range(steps):
    x, y, _ = compose_distract(64, 2, 16, g)
    l = torch.nn.functional.cross_entropy(m(x), y); opt.zero_grad(); l.backward(); opt.step()
m.eval(); m.record = True
x, y, _ = compose_distract(500, 2, 16, torch.Generator().manual_seed(9))
with torch.no_grad():
    acc = float(m(x).argmax(1).eq(y).float().mean())
gates = torch.stack([m.eta(t["m"]).mean(1) for t in m.trace], 1)        # (B, T)
eps = torch.stack([t["eps"].pow(2).mean(1) for t in m.trace], 1)
T = x.shape[1]
roles = {"pairs": slice(0, 4), "query+key": slice(4, 6), "distractors": slice(6, 22), "op": slice(22, 23)}
print(arm, "acc", round(acc, 3), "T", T)
for k, sl in roles.items():
    print(f"  {k:12s} gate {float(gates[:, sl].mean()):.3f}  eps^2 {float(eps[:, sl].mean()):.3f}")
blank = (x[:, 6:22] == 16)
print(f"  distractor blank gate {float(gates[:, 6:22][blank].mean()):.3f}  value gate {float(gates[:, 6:22][~blank].mean()):.3f}")
print("  learned: w_e %.2f w_h %.2f b_m %.2f eta0 %.3f eta1 %.3f lam_mean %.4f" % (
    float(m.w_e), float(m.w_h), float(m.b_m), float(torch.nn.functional.softplus(m.eta0_raw)),
    float(torch.nn.functional.softplus(m.eta_raw)), float(torch.sigmoid(m.lam_raw).mean())))
