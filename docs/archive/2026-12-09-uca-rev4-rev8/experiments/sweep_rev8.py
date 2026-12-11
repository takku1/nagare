"""Rev8 validation sweep (folds inside training op pairs only)."""
import sys, random, json, itertools
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"experiments"))
from uca import fabric as F, fabric_token as T, construct as C
import diag_rev7 as D
arch = sys.argv[1]
rng = random.Random(50); tasks = [F.sample_task(rng, D.TRAIN6) for _ in range(300)]
for label in ["canon", "set"]:
    data, _ = F.collect_enumerated(tasks, label=label)
    grid = itertools.product([80, 200], [3e-3], [32, 64]) if arch == "rel" else itertools.product([80, 200], [3e-3], [64, 256])
    for epochs, lr, size in grid:
        vals, ins = [], []
        for k, val in enumerate(D.FOLDS):
            tr = [x for x in data if (x[0].op1, x[0].op2) not in val]
            M = C.PolyRelational(d=size, seed=k) if arch == "rel" else C.PolyMLP(H=size, seed=k)
            T.train(M, tr, mask=None, comm=None, epochs=epochs, lr=lr, seed=k)
            r2 = random.Random(900+k)
            vt = [F.sample_task(r2, val) for _ in range(120)]
            it = [F.sample_task(r2, [c for c in D.TRAIN6 if c not in val]) for _ in range(120)]
            vals.append(F.success_rate(vt, "learned", params=M, steps=2))
            ins.append(F.success_rate(it, "learned", params=M, steps=2))
        print(json.dumps({"arch": arch, "label": label, "epochs": epochs, "lr": lr, "size": size, "val_mean": round(sum(vals)/3, 3),
                          "val": [round(v, 3) for v in vals], "in": [round(v, 3) for v in ins]}), flush=True)
