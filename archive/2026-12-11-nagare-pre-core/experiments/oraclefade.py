"""Oracle fading (Nemotron review 6.2.3): learn the now-gate's timing without labels by training with
g = (1 - f) oracle + f learned, f ramped 0 -> 1 over the first 60% of training, then fully learned.
Evaluation uses the learned gate only (now_fade = None, no oracle anywhere). [DEV] seeds 100-102.

    py experiments/oraclefade.py A2Gl,A2Nrl distractPmix,reselectmix 2500   -> results/oraclefade.jsonl
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdm import probes  # noqa: E402
from rdm.medium import build  # noqa: E402
from rdm.tasks import OUT, SUITE, VOCAB  # noqa: E402


def train_fade(m, task, steps, seed, lr=3e-3, batch=64, ramp=0.6):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    fn = SUITE[task][0]
    for i in range(steps):
        m.now_fade = min(1.0, i / (ramp * steps))
        x, y, *_ = fn(batch, g)
        loss = torch.nn.functional.cross_entropy(m(x), y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    m.now_fade = None


def main():
    arms = sys.argv[1].split(",")
    tasks = sys.argv[2].split(",")
    steps = int(sys.argv[3])
    out = ROOT / "results" / "oraclefade.jsonl"
    for arm in arms:
        for task in tasks:
            for s in (100, 101, 102):
                t0 = time.time()
                m = build(arm, VOCAB, OUT, 64)
                train_fade(m, task, steps, s)
                m.eval()
                rows = probes.reselect_probe(m, s) + probes.outcomes(m, s, Ps=(2, 3, 4), Ds=(16,))
                with out.open("a") as f:
                    for r in rows:
                        f.write(json.dumps(dict(arm=arm, task=task, seed=s, steps=steps, **r)) + "\n")
                sel = [r for r in rows if r["probe"] == "outcomes"]
                rs = [r for r in rows if r["probe"] == "reselect"]
                print(arm, task, s, "sel", " ".join(f"{r.get('selection', 0):.2f}" for r in sel),
                      "| resel", " ".join(f"{r['correct']:.2f}/{r['stale']:.2f}" for r in rs), f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
