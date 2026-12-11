"""Curriculum test (review 4): does a model that already USES the now-slot (distract-trained) learn reselection when
fine-tuned on it, where training on reselection from scratch lands at chance? [DEV] seeds 100-102.

    py experiments/curriculum.py A2G,A2Nr 750      -> results/curriculum.jsonl
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdm import probes  # noqa: E402
from rdm.medium import build  # noqa: E402
from rdm.tasks import OUT, VOCAB  # noqa: E402


def main():
    arms = sys.argv[1].split(",") if len(sys.argv) > 1 else ("A2G", "A2Nr")
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 750
    out = ROOT / "results" / "curriculum.jsonl"
    for arm in arms:
        for s in (100, 101, 102):
            m = build(arm, VOCAB, OUT, 64)
            sd = torch.load(ROOT / "results" / "ckpt" / "s3b" / f"{arm}_distractPmix_1500_0.003_{s}.pt")
            miss = m.load_state_dict(sd, strict=False).missing_keys       # pre-DFO ckpts lack the edge-index buffers
            assert set(miss) <= {"e_i", "e_j"}, miss
            tr = probes.train(m, "reselectmix", steps, s + 7, lr=1e-3)
            m.eval()
            rows = probes.reselect_probe(m, s) + probes.outcomes(m, s, Ps=(2, 3, 4), Ds=(16,))
            with out.open("a") as f:
                for r in rows:
                    f.write(json.dumps(dict(arm=arm, seed=s, ft_steps=steps, **r)) + "\n")
            rs = [r for r in rows if r["probe"] == "reselect"]
            print(arm, s, "reselect P2/3/4 correct/stale", " ".join(f"{r['correct']:.2f}/{r['stale']:.2f}" for r in rs), flush=True)


if __name__ == "__main__":
    main()
