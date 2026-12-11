"""Rev15 trainer / evaluator (uca-tests/unified-computational-architecture-rev15.md, §12-§13).

  py experiments/run15.py --kinds GX15,BIL15 --tasks role,kk --seeds 100,101,102 [--lrs 0.003] [--steps 1000]
                          [--size 39] [--out name] [--threads 4]
  task "multi:core6" trains one checkpoint on a round robin of tasks (tasks15.MULTI) and evaluates each.

Selection (§12): validation data (seed 5000+s) from the TRAIN distribution picks LR and checkpoint;
evaluation data (seed 9000+s) from the EVAL distribution is reported. Rows -> results/<out>.jsonl, resumable.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
from osc import baselines15 as BL, tasks15 as T  # noqa: E402
from osc.tasks14 import OP0  # noqa: E402

SIZES = {}


def size_of(kind):
    if kind not in SIZES:
        SIZES[kind] = BL.matched_size(kind, T.VOCAB, T.OUT)
    return SIZES[kind]


def acc(m, x, y, **kw):
    with torch.no_grad():
        return float((m(x, **kw).argmax(-1) == y).float().mean())


def pair_correct(m, P, g, n):
    x, y, x2, y2, _ = T.binding_graded(n, P, g, twins=True)
    with torch.no_grad():
        return float(((m(x).argmax(-1) == y) & (m(x2).argmax(-1) == y2)).float().mean())


def gate_report(m, x):
    from osc.fabric15 import so4_act, so4_act_q
    """§13 instrumentation: gate value by token category, sigmoid slope, query drift on operator steps, |q|."""
    if not getattr(m, "query", None) == "register":
        return {}
    m.record = True
    with torch.no_grad():
        m(x)
    m.record = False
    c = m.trace["c"]                                    # (B, T, 1) or (B, T)
    c = c.reshape(c.shape[0], c.shape[1], -1).mean(-1)
    cat = {"val": (x < 8), "key": (x >= 8) & (x < 16), "blank": x == 16, "query": x == 17, "op": x >= OP0}
    out = {f"gate_{k}": round(float(c[v].mean()), 4) for k, v in cat.items() if v.any()}
    out["gate_slope"] = round(float((c * (1 - c)).mean()), 4)
    qs = m.trace["q"]
    drifts, mags = [], []
    for t in range(1, len(qs)):
        (ar, ai), (br, bi) = qs[t - 1], qs[t]
        act = getattr(m, "act", False)
        if act in ("so4", "so4q"):          # rev16 §9.5 residual drift: compare with the intended action A_t q_{t-1}
            ar, ai = (so4_act if act == "so4" else so4_act_q)(ar, ai, m.psi[x[:, t]])
        elif act:
            ps = m.psi[x[:, t]]
            ar, ai = ar * torch.cos(ps) - ai * torch.sin(ps), ar * torch.sin(ps) + ai * torch.cos(ps)
        dot = (ar * br + ai * bi).sum(-1)
        n = torch.sqrt((ar * ar + ai * ai).sum(-1)) * torch.sqrt((br * br + bi * bi).sum(-1)) + 1e-8
        d = 1 - dot / n
        sel = x[:, t] >= OP0
        if sel.any():
            drifts.append(d[sel])
        mags.append(torch.sqrt(br * br + bi * bi).mean(-1))
    if drifts:
        out["qdrift_op"] = round(float(torch.cat(drifts).mean()), 5)
    out["q_abs_final"] = round(float(mags[-1].mean()), 4)
    return out


def train_eval(task, kind, seed, steps=1000, lr=3e-3, batch=64, clip=1.0, ckpt=100, eval_n=1000, size=None):
    torch.manual_seed(seed)
    size = size or size_of(kind)[0]
    m = BL.build(kind, T.VOCAB, T.OUT, size)
    multi = task.startswith("multi:")
    names = T.MULTI[task[6:]] if multi else [task]
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    g = torch.Generator().manual_seed(1000 + seed)
    val = {t: T.SUITE[t][0](eval_n, torch.Generator().manual_seed(5000 + seed))[:2] for t in names}
    best, best_state, best_step, curve, diverged, gnorm = -1.0, None, 0, [], False, {}
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        t = names[(step - 1) % len(names)]
        x, y, _ = T.SUITE[t][0](batch, g)
        loss = Fn.cross_entropy(m(x), y)
        if not torch.isfinite(loss):
            diverged = True
            break
        opt.zero_grad(); loss.backward()
        if hasattr(m, "u_c") and step in (1, 10, 100, steps):
            gnorm[str(step)] = round(float(torch.cat([m.u_c.grad.flatten(), m.b_c.grad.view(1)]).norm()), 6)
        torch.nn.utils.clip_grad_norm_(m.parameters(), clip); opt.step()
        if step % ckpt == 0 or step == steps:
            va = sum(acc(m, *val[t]) for t in names) / len(names)
            curve.append(round(va, 3))
            if va > best:
                best, best_state, best_step = va, copy.deepcopy(m.state_dict()), step
    train_s = time.perf_counter() - t0
    if best_state is not None:
        m.load_state_dict(best_state)
    row = {"task": task, "model": kind, "seed": seed, "lr": lr, "steps": steps, "size": size,
           "params": BL.n_params(m), "val_best": best, "best_step": best_step, "val_curve": curve,
           "train_s": round(train_s, 1), "diverged": diverged, "gate_grad": gnorm}
    accs = {}
    for t in names:
        x, y, _ = T.SUITE[t][1](eval_n, torch.Generator().manual_seed(9000 + seed))
        accs[t] = acc(m, x, y)
        if t.startswith("bg") and t[2:].isdigit() and int(t[2:]) > 1:
            accs[t + "_pc"] = pair_correct(m, int(t[2:]), torch.Generator().manual_seed(9500 + seed), eval_n)
        if not multi:
            row.update(gate_report(m, x[:300]))
            if hasattr(m, "stats"):
                with torch.no_grad():
                    m(x[:200])
                row.update({k: round(v, 4) for k, v in m.stats.items()})
    row["acc"] = accs[names[0]] if not multi else sum(accs[t] for t in names) / len(names)
    row["accs"] = accs
    return row


def run_rows(out, kinds, tasks, seeds, lrs, steps, size=None):
    p = ROOT / "results" / f"{out}.jsonl"
    have = set()
    if p.exists():
        have = {(r["task"], r["model"], r["seed"], r["lr"], r["size"]) for r in
                map(json.loads, filter(str.strip, p.read_text().splitlines()))}
    with p.open("a") as f:
        for task in tasks:
            for kind in kinds:
                for seed in seeds:
                    for lr in lrs:
                        sz = size or size_of(kind)[0]
                        if (task, kind, seed, lr, sz) in have:
                            continue
                        r = train_eval(task, kind, seed, steps=steps, lr=lr, size=sz)
                        f.write(json.dumps(r) + "\n"); f.flush()
                        extra = " ".join(f"{k}={v:.3f}" for k, v in r["accs"].items()) if len(r["accs"]) > 1 else ""
                        pc = f" pc={r['accs'][task + '_pc']:.3f}" if task + "_pc" in r["accs"] else ""
                        print(seed, task, kind, lr, sz, f"acc={r['acc']:.3f}{pc}", extra, f"{r['train_s']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds"); ap.add_argument("--tasks"); ap.add_argument("--seeds")
    ap.add_argument("--lrs", default="0.003"); ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--out", default="dev15"); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    run_rows(a.out, a.kinds.split(","), a.tasks.split(","), [int(s) for s in a.seeds.split(",")],
             [float(v) for v in a.lrs.split(",")], a.steps, a.size)
