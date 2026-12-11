import sys, random, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"experiments"))
from uca import fabric as F, fabric_token as T
import diag_rev7 as D
rng = random.Random(50); tasks = [F.sample_task(rng, D.TRAIN6) for _ in range(300)]
data, _ = F.collect_enumerated(tasks, label="contract")
for spec in sys.argv[1:]:
    arch, mask, comm = spec.split(":")
    row = {"arch": arch, "mask": mask, "comm": comm}
    for k, val in enumerate(D.FOLDS):
        tr = [d for d in data if (d[0].op1, d[0].op2) not in val]
        M = T.TokenFabric(seed=k) if arch == "token" else T.CentralMLP(seed=k)
        T.train(M, tr, mask=mask, comm=comm, seed=k)
        r2 = random.Random(900+k)
        vt = [F.sample_task(r2, val) for _ in range(120)]
        it = [F.sample_task(r2, [c for c in D.TRAIN6 if c not in val]) for _ in range(120)]
        for nm, ts in (("in", it), ("val", vt)):
            for st in (2, 6):
                row.setdefault(f"{nm}_s{st}", []).append(round(F.success_rate(ts, "learned", params=M, mask=mask, comm=comm, steps=st), 3))
        if comm == "on":
            sh = [F.sample_task(random.Random(5000+i), val) for i in range(len(vt))]
            row.setdefault("val_shuffle_s6", []).append(round(sum(F.run_episode(x, "learned", params=M, seed=i, mask=mask, comm="shuffle", shuffle_task=sh[i]).success for i, x in enumerate(vt))/len(vt), 3))
    row["params"] = M.n_params()
    print(json.dumps(row), flush=True)
