import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from rdm.medium import build
from rdm.tasks import OUT, VOCAB
from rdm.tasks_base import binding_graded
for leak in (0.0, 0.125, 0.25):
    torch.manual_seed(100); g = torch.Generator().manual_seed(100)
    m = build("A2", VOCAB, OUT, 64, leak=leak if leak > 0 else 1e-9); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(300):
        x, y, _ = binding_graded(64, 4, g); l = torch.nn.functional.cross_entropy(m(x), y); opt.zero_grad(); l.backward(); opt.step()
    x, y, x2, y2, _ = binding_graded(1000, 4, torch.Generator().manual_seed(5), twins=True)
    with torch.no_grad(): pc = float((m(x).argmax(1).eq(y) & m(x2).argmax(1).eq(y2)).float().mean())
    print("slow fraction", leak, "pc", round(pc, 3), flush=True)
