"""DB1 (brain/developmental/ai/benchmarks.md): A-not-B on RDM-01.

Episode: [k, A] x n_A, [k, B], D distractors (BLANK or value tokens), QUERY, k  ->  B  (the newest binding of k).
A != B. Train with n_A in 0..6, D in {0,4,8,16} (one (n_A, D) per batch). Test on a grid including extrapolation
(n_A = 12, D = 32). Report accuracy (answer B) and the perseveration rate (answer A).
Prediction (HP-D P1/P3; developmental/05): systems without a protected hold show B-accuracy falling with n_A
(latent history wins) and with D; a latched hold is flat.
Output: results/db1_a_not_b.jsonl
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch

from rdm.medium import build
from rdm.tasks import OUT, VOCAB
from rdm.tasks_base import BLANK, QUERY


def task(n, nA, D, g):
    k = torch.randint(8, 16, (n, 1), generator=g)
    perm = torch.stack([torch.randperm(8, generator=g)[:2] for _ in range(n)])
    A, B = perm[:, :1], perm[:, 1:]
    parts = [torch.cat([k, A], 1)] * nA + [torch.cat([k, B], 1)]
    d = torch.where(torch.rand(n, D, generator=g) < 0.5, torch.full((n, D), BLANK), torch.randint(0, 8, (n, D), generator=g))
    x = torch.cat(parts + [d, torch.full((n, 1), QUERY), k], 1)
    return x, B.squeeze(1), A.squeeze(1)


def main(arms=("A2", "A3s", "A3sX", "A3sL"), seeds=(100, 101, 102), steps=1000):
    out = Path(__file__).resolve().parents[2] / "results" / "db1_a_not_b.jsonl"
    with open(out, "w") as f:
        for arm in arms:
            for seed in seeds:
                torch.manual_seed(seed)
                g = torch.Generator().manual_seed(seed)
                m = build(arm, VOCAB, OUT, 64)
                opt = torch.optim.Adam(m.parameters(), lr=3e-3)
                for i in range(steps):
                    nA = int(torch.randint(0, 7, (1,), generator=g)); D = (0, 4, 8, 16)[i % 4]
                    x, y, _ = task(64, nA, D, g)
                    loss = torch.nn.functional.cross_entropy(m(x), y)
                    opt.zero_grad(); loss.backward(); opt.step()
                for nA in (0, 2, 6, 12):
                    for D in (0, 8, 16, 32):
                        x, y, a = task(1000, nA, D, torch.Generator().manual_seed(7))
                        with torch.no_grad():
                            p = m(x).argmax(1)
                        r = dict(arm=arm, seed=seed, nA=nA, D=D, accB=round(float(p.eq(y).float().mean()), 4),
                                 persevA=round(float(p.eq(a).float().mean()), 4))
                        f.write(json.dumps(r) + "\n"); f.flush()
                print(arm, seed, "done", flush=True)


if __name__ == "__main__":
    main()
