import sys, random, json, itertools
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"experiments"))
from uca import fabric as F, fabric_token as T
import diag_rev7 as D
rng = random.Random(50); tasks = [F.sample_task(rng, D.TRAIN6) for _ in range(300)]
data, _ = F.collect_enumerated(tasks, label="contract")
spec = sys.argv[1]; mask, comm = spec.split(":")
for epochs, lr, d in itertools.product([80, 200], [3e-3, 1e-2], [32, 64]):
    vals, ins = [], []
    for k, val in enumerate(D.FOLDS):
        tr = [x for x in data if (x[0].op1, x[0].op2) not in val]
        M = T.train(T.TokenFabric(d=d, seed=k), tr, mask=mask, comm=comm, epochs=epochs, lr=lr, seed=k)
        r2 = random.Random(900+k)
        vt = [F.sample_task(r2, val) for _ in range(120)]
        it = [F.sample_task(r2, [c for c in D.TRAIN6 if c not in val]) for _ in range(120)]
        vals.append(F.success_rate(vt, "learned", params=M, mask=mask, comm=comm, steps=2))
        ins.append(F.success_rate(it, "learned", params=M, mask=mask, comm=comm, steps=2))
    print(json.dumps({"spec": spec, "epochs": epochs, "lr": lr, "d": d, "val_mean": round(sum(vals)/3, 3), "val": [round(v, 3) for v in vals], "in": [round(v, 3) for v in ins]}), flush=True)
