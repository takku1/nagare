"""E4 lifecycle probe: where does forgetting live?

A-B-A on fixed disjoint 32-pair sets (same protocol as E2), three arms:
  intact      full plasticity throughout (replicates E2: expect B forgotten).
  gatefrozen  write-gate params (dw_ev/dw_eu/dw_eb) frozen after phase A;
              slow weights keep learning. If B survives, the forgetting is
              gate-driven (B-phase gate re-specialization); if not, it is
              slow-weight overwrite via plastic-shaped gradients.
  staticgate  gate params frozen at init (random static gating); separates
              "a learned gate" from "any gate" for acquisition speed.
Final eval of A and B under BOTH intact and no-write dynamics: if no-write
eval recovers B where intact eval fails, the loss is accessibility
(downstream/decoding), not storage.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2_savings import acc_on, fixed_sets, train  # noqa: E402
from bench.run import make  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--train-len", type=int, default=128)
    ap.add_argument("--probe-every", type=int, default=100)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(100)
    setA, setB = fixed_sets()
    result = {"scope": "E4 gate-freeze lifecycle; A-B-A fixed disjoint sets",
              "design": {"steps_per_phase": args.steps, "pairs_per_set": 32}}
    for label, freeze_at, freeze_init in (("intact", None, False),
                                          ("gatefrozen", "B", False),
                                          ("staticgate", None, True)):
        torch.manual_seed(100)
        m = make("N5k:64", 1024, 1024)
        gate_params = [m.dw_ev, m.dw_eu, m.dw_eb]
        if freeze_init:
            for p in gate_params:
                p.requires_grad_(False)
        curves = {}
        t0 = time.time()
        for phase, ps, seed in (("A1", setA, 1000), ("B", setB, 2000), ("A2", setA, 3000)):
            if freeze_at == phase:
                for p in gate_params:
                    p.requires_grad_(False)
            curves[phase] = train(m, ps, args.steps, args.batch, args.train_len,
                                  seed, probe_every=args.probe_every)
        m.eval()
        evals = {}
        for mode in ("intact", "nowrite"):
            nw = mode == "nowrite"
            evals[mode] = {"A": round(acc_on(m, setA, T=args.train_len, no_write=nw), 4),
                           "B": round(acc_on(m, setB, T=args.train_len, no_write=nw), 4)}
        result[label] = {"curves": {k: v[:4] for k, v in curves.items()},
                         "final_evals": evals, "seconds": round(time.time() - t0, 1)}
        print(label, "A1[25,50]:", curves["A1"][0][1], curves["A1"][1][1],
              "B[25]:", curves["B"][0][1], "A2[25]:", curves["A2"][0][1],
              "intact-eval", evals["intact"], "nowrite-eval", evals["nowrite"], flush=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
