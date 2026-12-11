"""Rev7 diagnosis: where does compositional generalization fail? Uses only rev6
training combinations; validation folds hold out combos from that set."""
import pickle, random, sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from uca import fabric as F, fabric_torch as FT

SCR = Path(sys.argv[1]) if len(sys.argv) > 1 and "/" in sys.argv[1] else Path(__file__).resolve().parents[1] / "results" / "_scratch"
TEST = [("sub","mul"),("mul","add"),("add","sub")]
TRAIN6 = [c for c in F.all_combos() if c not in TEST]
FOLDS = [[TRAIN6[0],TRAIN6[3]],[TRAIN6[1],TRAIN6[4]],[TRAIN6[2],TRAIN6[5]]]

def traces(seed=50, n=300):
    f = SCR / f"tr{seed}.pkl"
    if f.exists(): return pickle.load(open(f,"rb"))
    rng = random.Random(seed); tasks = [F.sample_task(rng, TRAIN6) for _ in range(n)]
    data, spent = F.collect_traces(tasks, seed=seed)
    pickle.dump((tasks, data, spent), open(f,"wb")); return tasks, data, spent

def unit_acc(M, tasks, mask, comm):
    """Teacher-forced per-unit accuracy: t0 picks inner; out (t0 ready) picks goal."""
    ok = {"t0":0, "out":0}
    for t in tasks:
        tr = M.traj(t, 6, mask, comm)
        P = {k: F.pvar(i) for i,k in enumerate(F.INPUTS)}
        inner = F.POPS[t.op1](P[t.a], P[t.b]); P2 = dict(P, t0=inner)
        for sl, ids, poly, target in [("t0", set(F.INPUTS), P, inner), ("out", set(F.SRCS), P2, t.goal_poly())]:
            c = F.generate(ids, sl, [])
            X = np.array([F.enc_action(a, M.names) for a in c])
            a = c[int(np.argmax(M.score(X, tr[-1][sl])))]
            ok[sl] += a[0] != "abstain" and F._poly_of(a, poly, {}) == target
    return {k: v/len(tasks) for k,v in ok.items()}

if __name__ == "__main__":
    tasks, data, spent = traces()
    combo = lambda t: (t.op1, t.op2)
    out = []
    for k, val in enumerate(FOLDS):
        tr = [d for d in data if combo(d[0]) not in val]
        M = FT.train(tr, mask=sys.argv[2], comm="on", seed=k)
        rng = random.Random(900+k)
        vt = [F.sample_task(rng, val) for _ in range(120)]
        it = [F.sample_task(rng, [c for c in TRAIN6 if c not in val]) for _ in range(120)]
        r = {"fold": k, "val": val,
             "in_succ": F.success_rate(it, "learned", params=M, mask=sys.argv[2]),
             "val_succ": F.success_rate(vt, "learned", params=M, mask=sys.argv[2]),
             "in_unit": unit_acc(M, it, sys.argv[2], "on"), "val_unit": unit_acc(M, vt, sys.argv[2], "on")}
        print(json.dumps(r), flush=True); out.append(r)
