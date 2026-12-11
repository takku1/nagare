import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from rdm.medium import build
from rdm.tasks import OUT, VOCAB
from rdm.tasks_base import binding_graded
for eta in (0.5, 0.1, 0.02):
  for lam in (0.999, 0.9):
    torch.manual_seed(100); g = torch.Generator().manual_seed(100)
    m = build("A1", VOCAB, OUT, 64, eta_init=eta, lam_init=lam); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(600):
        x, y, _ = binding_graded(64, 4, g); l = torch.nn.functional.cross_entropy(m(x), y); opt.zero_grad(); l.backward(); opt.step()
    x, y, x2, y2, _ = binding_graded(1000, 4, torch.Generator().manual_seed(5), twins=True)
    with torch.no_grad(): pc = float((m(x).argmax(1).eq(y) & m(x2).argmax(1).eq(y2)).float().mean())
    print(f"Hebb eta {eta} lam {lam}: bg4 pc {pc:.3f}", flush=True)
