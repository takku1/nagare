import sys, random, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"experiments"))
from uca import fabric as F, fabric_torch as FT
import diag_rev7 as D
mask = sys.argv[1]
rng = random.Random(50); tasks = [F.sample_task(rng, D.TRAIN6) for _ in range(300)]
for label in ["random", "canon", "set"]:
    data, charged = F.collect_enumerated(tasks, label=label, seed=0)
    row = {"label": label, "charged_per_task": charged/len(tasks)}
    for k, val in enumerate(D.FOLDS):
        tr = [d for d in data if (d[0].op1, d[0].op2) not in val]
        M = FT.train(tr, mask=mask, comm="on", seed=k)
        r2 = random.Random(900+k)
        vt = [F.sample_task(r2, val) for _ in range(120)]
        it = [F.sample_task(r2, [c for c in D.TRAIN6 if c not in val]) for _ in range(120)]
        for nm, ts in (("in", it), ("val", vt)):
            for st in (2, 6):
                row.setdefault(f"{nm}_s{st}", []).append(round(F.success_rate(ts, "learned", params=M, mask=mask, steps=st), 3))
    print(json.dumps(row), flush=True)
