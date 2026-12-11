"""Check the rebuilt probes reproduce known Sprint 2-3 numbers on the existing D=16 checkpoints. [DEV]"""
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from rdm import probes
from rdm.medium import build
from rdm.tasks import OUT, VOCAB
out = ROOT / "results" / "suite_validate.jsonl"; out.unlink(missing_ok=True)
for arm in ("A2", "A3s"):
    for seed in (100, 101, 102):
        m = build(arm, VOCAB, OUT, 64); m.eval()
        m.load_state_dict(torch.load(ROOT / "results" / "ckpt" / f"{arm}_distract16_{seed}.pt"))
        rows = probes.tag_margin(m, seed) + probes.pointer_swap(m, seed) + probes.basin(m, seed) + probes.compute(m)
        with out.open("a") as f:
            for r in rows: f.write(json.dumps(dict(arm=arm, seed=seed, **r)) + "\n")
        tm = " ".join(f"P{r['P']}:{r['acc']:.2f}" for r in rows if r["probe"] == "tag_margin")
        ps = {r["cond"]: r for r in rows if r["probe"] == "pointer_swap"}
        b = next(r for r in rows if r["probe"] == "basin" and "rho_mean" in r)
        br = " ".join(f"r{r['r']}:{r['return_rate']:.2f}" for r in rows if r["probe"] == "basin" and "r" in r)
        c = next(r for r in rows if r["probe"] == "compute")
        print(f"{arm} {seed} | {tm} | intact {ps['intact']['follow_A']:.2f} swapC {ps['swap_I_from_C']['follow_A']:.2f}/{ps['swap_I_from_C']['follow_C']:.2f} "
              f"noI {ps['no_I']['follow_A']:.2f}/{ps['no_I']['follow_C']:.2f} PR {ps['I_sparsity']['participation']:.0f} | "
              f"basin settled {b['acc_settled']:.2f} rho {b['rho_mean']:.2f} contr {b['frac_contracting']:.2f} chg {b['step_change']:.3f} {br} | "
              f"{c['flops_per_step']:.0f} flop/step {c['wall_ms_per_step_b64']:.2f}ms", flush=True)
