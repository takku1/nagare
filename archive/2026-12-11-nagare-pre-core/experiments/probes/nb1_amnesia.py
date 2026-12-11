"""NB1 / D1 (brain/neuropsychology/ai/benchmarks.md): amnesia vs short-term wipe on RDM-01.

Task: 2 key-value pairs, D filler tokens (BLANK or value), QUERY, key, op -> (value + op) mod 8. Distractors come
BEFORE the query (the condition RDM-01 handles). Train on D in {0, 4, 16}; evaluate at D = 0 and D = 16.

Lesions (eval only):
  intact
  amnesia_study   S write off during the study steps (no new storage of the pairs); decay left on
  amnesia_all     S write off at every step
  stm_wipe        z reset to 0 right after study (the fast state is wiped); S intact
  wipe+amnesia    both
Prediction (D1, H.M. vs K.F.): amnesia -> chance at D=16 (maybe above chance at D=0 for the LAST pair, if z holds
it); stm_wipe -> near intact at both delays (bindings live in S, not in z).
Output: results/nb1_amnesia.jsonl
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch

from rdm.medium import build
from rdm.tasks import OUT, VOCAB, _pairs, _col
from rdm.tasks_base import BLANK, QUERY, OP0

P = 2
STUDY = 2 * P


def task(n, D, g):
    x0, keys, vals = _pairs(n, P, g)
    ar = torch.arange(n)
    q = torch.randint(0, P, (n,), generator=g)
    o = torch.randint(0, 4, (n,), generator=g)
    d = torch.where(torch.rand(n, D, generator=g) < 0.5, torch.full((n, D), BLANK), torch.randint(0, 8, (n, D), generator=g))
    x = torch.cat([x0, d, torch.full((n, 1), QUERY), _col(keys[ar, q]), _col(OP0 + o)], 1)
    return x, (vals[ar, q] + o) % 8, q


def make_hook(cond):
    def hook(t, st):
        ctrl = {}
        if cond in ("amnesia_study", "wipe+amnesia") and t < STUDY:
            ctrl["write"] = False
        if cond == "amnesia_all":
            ctrl["write"] = False
        if cond in ("stm_wipe", "wipe+amnesia") and t == STUDY:
            z, S, m, abar = st
            st = (torch.zeros_like(z), S, m, abar)
        return st, ctrl
    return hook


CONDS = ["intact", "amnesia_study", "amnesia_all", "stm_wipe", "wipe+amnesia"]


def main(arms=("A3s", "A2"), seeds=(100, 101, 102), steps=1000):
    out = Path(__file__).resolve().parents[2] / "results" / "nb1_amnesia.jsonl"
    with open(out, "w") as f:
        for arm in arms:
            for seed in seeds:
                torch.manual_seed(seed)
                g = torch.Generator().manual_seed(seed)
                m = build(arm, VOCAB, OUT, 64)
                opt = torch.optim.Adam(m.parameters(), lr=3e-3)
                for i in range(steps):
                    D = (0, 4, 16)[i % 3]
                    x, y, _ = task(64, D, g)
                    loss = torch.nn.functional.cross_entropy(m(x), y)
                    opt.zero_grad(); loss.backward(); opt.step()
                for D in (0, 16):
                    x, y, q = task(2000, D, torch.Generator().manual_seed(7))
                    for cond in CONDS:
                        with torch.no_grad():
                            pred = m(x, hook=make_hook(cond)).argmax(1)
                        ok = pred.eq(y).float()
                        r = dict(arm=arm, seed=seed, D=D, cond=cond, acc=round(float(ok.mean()), 4),
                                 acc_first_pair=round(float(ok[q == 0].mean()), 4),
                                 acc_last_pair=round(float(ok[q == 1].mean()), 4))
                        f.write(json.dumps(r) + "\n"); f.flush()
                        print(r, flush=True)


if __name__ == "__main__":
    main()
