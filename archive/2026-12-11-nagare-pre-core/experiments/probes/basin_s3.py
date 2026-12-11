"""Basin test (theory §4.5) on binding-trained media: A2 (tanh) vs A2 with linear phi. Seeds 100-102, bg4, 1500 steps. [DEV]"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from rdm import probes
from rdm.medium import build
from rdm.tasks import OUT, VOCAB
out = ROOT / "results" / "s3_basin.jsonl"; out.unlink(missing_ok=True)
for name, over in (("A2", {}), ("A2lin", {"linear": True})):
    for seed in (100, 101, 102):
        m = build("A2", VOCAB, OUT, 64, **over)
        tr = probes.train(m, "bg4", 1500, seed); m.eval()
        acc = probes.eval_task(m, "bg4", seed)
        rows = probes.basin(m, seed, P=4)
        with out.open("a") as f:
            for r in rows: f.write(json.dumps(dict(arm=name, seed=seed, bg4=acc, **r)) + "\n")
        b = rows[0]
        extra = "" if not b.get("valid") else (f"settled {b['acc_settled']:.2f} chg {b['step_change']:.3f} rho {b['rho_mean']:.2f} "
                 f"contr {b['frac_contracting']:.2f} | " + " ".join(f"r{r['r']}:{r['return_rate']:.2f}" for r in rows[1:]))
        print(f"{name} {seed} bg4 {acc:.3f} readout {b['acc_readout']:.2f} {extra}", flush=True)
