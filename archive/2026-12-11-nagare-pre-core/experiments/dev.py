"""Development runs for RDM-01 (seeds 100-102 only; results are [DEV], never evidence).

    py experiments/dev.py --arms A0,A1,A2,A3s --tasks bg4,distract16 --steps 1500
Writes one JSON row per (arm, task, seed) to results/<out>.jsonl. Binding tasks also report pair-correct.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdm.baselines import build_baseline  # noqa: E402
from rdm.medium import build  # noqa: E402
from rdm.tasks import OUT, SUITE, VOCAB  # noqa: E402
from rdm.tasks_base import binding_graded  # noqa: E402


def pair_correct(model, P, g, n=1000):
    x, y, x2, y2, _ = binding_graded(n, P, g, twins=True)
    with torch.no_grad():
        a = model(x).argmax(1).eq(y) & model(x2).argmax(1).eq(y2)
    return float(a.float().mean())


def make(arm, units):
    """Arm names: RDM arms (A0, A2, A3s, ...), optionally '@N' for a unit count (A0@576 = state-matched A0),
    or external baselines GRU / GDN."""
    if arm in ("GRU", "GDN"):
        return build_baseline(arm, VOCAB, OUT)
    name, _, n = arm.partition("@")
    return build(name, VOCAB, OUT, int(n) if n else units)


def state_reals(model):
    if hasattr(model, "state_reals"):
        return model.state_reals()
    live = int(model.A.sum()) if model.write != "none" else 0
    return model.N * (1 + (2 if model.gate != "none" else 0)) + live


def run(arm, task, seed, steps, lr, units, batch, save=None):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = make(arm, units)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train, test = SUITE[task]
    t0 = time.time()
    for _ in range(steps):
        x, y, *_ = train(batch, g)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    ge = torch.Generator().manual_seed(10_000 + seed)
    model.eval()
    with torch.no_grad():
        x, y, *_ = test(1000, ge)
        acc = float(model(x).argmax(1).eq(y).float().mean())
    row = dict(arm=arm, task=task, seed=seed, steps=steps, lr=lr, units=units, acc=acc,
               params=sum(p.numel() for p in model.parameters()), eff_params=model.effective_params(),
               state=state_reals(model), sec=round(time.time() - t0, 1), loss=float(loss.detach()))
    if task == "bgcap":
        row["pc"] = pair_correct(model, 6, ge)
        row["pc8"] = pair_correct(model, 8, ge)
    elif task.startswith("bg"):
        row["pc"] = pair_correct(model, int(task[2:]), ge)
    if save:
        Path(save).mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), Path(save) / f"{arm}_{task}_{seed}.pt")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A0,A1,A2,A3s")
    ap.add_argument("--tasks", default="bg4")
    ap.add_argument("--seeds", default="100,101,102")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--units", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default="dev")
    ap.add_argument("--save", default="", help="directory for checkpoints (results/ckpt/...)")
    a = ap.parse_args()
    out = ROOT / "results" / f"{a.out}.jsonl"
    done = set()
    if out.exists():                                   # resume: skip (arm, task, seed, steps) rows already written
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["arm"], r["task"], r["seed"], r["steps"]))
    for task in a.tasks.split(","):
        for arm in a.arms.split(","):
            for s in map(int, a.seeds.split(",")):
                if (arm, task, s, a.steps) in done:
                    print("skip", arm, task, s, flush=True)
                    continue
                r = run(arm, task, s, a.steps, a.lr, a.units, a.batch, (ROOT / a.save) if a.save else None)
                print(json.dumps(r), flush=True)
                with out.open("a") as f:
                    f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
