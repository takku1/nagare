import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from rdm.medium import build
from rdm.tasks import OUT, VOCAB, _pairs, _col
from rdm.tasks_base import BLANK, QUERY, OP0
def task(n, D, g, pre):
    x0, keys, vals = _pairs(n, 2, g); ar = torch.arange(n)
    q = torch.randint(0, 2, (n,), generator=g); o = torch.randint(0, 4, (n,), generator=g)
    d = torch.where(torch.rand(n, D, generator=g) < 0.5, torch.full((n, D), BLANK), torch.randint(0, 8, (n, D), generator=g))
    if pre: x = torch.cat([x0, d, torch.full((n, 1), QUERY), _col(keys[ar, q]), _col(OP0 + o)], 1)
    else:   x = torch.cat([x0, torch.full((n, 1), QUERY), _col(keys[ar, q]), d, _col(OP0 + o)], 1)
    return x, (vals[ar, q] + o) % 8
for arm in sys.argv[1].split(","):
  for pre in ((False,) if len(sys.argv) > 2 else (True, False)):
    torch.manual_seed(100); g = torch.Generator().manual_seed(100)
    m = build(arm, VOCAB, OUT, 64); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 1000):
        x, y = task(64, 16, pre, g) if False else task(64, 16, g, pre)
        l = torch.nn.functional.cross_entropy(m(x), y); opt.zero_grad(); l.backward(); opt.step()
    x, y = task(1000, 16, torch.Generator().manual_seed(5), pre)
    with torch.no_grad(): print(arm, "distractors BEFORE query" if pre else "distractors AFTER query", round(float(m(x).argmax(1).eq(y).float().mean()), 3), flush=True)
