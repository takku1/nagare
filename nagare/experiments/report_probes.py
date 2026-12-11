"""Report probes on the saved Sprint 4 checkpoints (results/ckpt/s4), loaded into rdm/core.py. [DEV] seeds 100-102.

1. parity on trained weights: core vs medium outputs on reselection, max |dy|
2. capacity x delay: selection at P = 2/3/4/6/8 x D = 0/16/64 (trained P <= 4, D = 16), reselection at D = 16/64
3. memory: synaptic tensor bytes, and autograd saved-activation bytes per training step (batch 64, distractPmix),
   measured with saved_tensors_hooks (unique storages), for medium.Medium vs core.Nagare

    py experiments/report_probes.py        -> results/report_probes.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdm import probes  # noqa: E402
from rdm.core import build_core  # noqa: E402
from rdm.medium import build  # noqa: E402
from rdm.tasks import OUT, SUITE, VOCAB, reselect  # noqa: E402

CK = ROOT / "results" / "ckpt" / "s4"
RUNS = [("A2Gl", "N1", "fade"), ("A2Nrl", "N1u", "fade"), ("A2Nrl", "N1u", "nofade"), ("A2", "N0", "plain")]


def saved_bytes(m, x, y):
    seen, total = set(), [0]

    def pack(t):
        key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        if key not in seen:
            seen.add(key); total[0] += key[1]
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = torch.nn.functional.cross_entropy(m(x), y)
    loss.backward()
    return total[0]


def main():
    out = ROOT / "results" / "report_probes.jsonl"
    rows = []
    for med_arm, core_arm, tag in RUNS:
        for s in (100, 101, 102):
            f = CK / f"{med_arm}_{tag}_2500_resel_2000_{s}.pt"
            if not f.exists():
                print("missing", f.name); continue
            sd = torch.load(f, map_location="cpu")
            med = build(med_arm, VOCAB, OUT, 64); med.load_state_dict(sd, strict=False); med.eval()
            core = build_core(core_arm, VOCAB, OUT, 64).load_medium(sd).eval()
            x, _, _ = reselect(500, 2, 16, torch.Generator().manual_seed(9))
            with torch.no_grad():
                dy = float((core(x) - med(x)).abs().max())
            base = dict(arm=core_arm, medium_arm=med_arm, schedule=tag, seed=s)
            rows.append(dict(probe="parity_trained", max_abs_dy=dy, **base))
            for D in (0, 16, 64):
                for r in probes.outcomes(core, s, Ps=(2, 3, 4, 6, 8), Ds=(D,)):
                    rows.append(dict(**base, **r))
            for D in (16, 64):
                for r in probes.reselect_probe(core, s, Ps=(2, 3, 4), D=D):
                    rows.append(dict(**base, **r))
            sel = {(r["P"], r["D"]): r["selection"] for r in rows if r.get("probe") == "outcomes" and r["seed"] == s
                   and r["arm"] == core_arm and r["schedule"] == tag}
            print(core_arm, tag, s, f"parity {dy:.1e}", " ".join(f"D{D}:" + "/".join(f"{sel[(P, D)]:.2f}" for P in (2, 3, 4, 6, 8))
                                                             for D in (0, 16, 64)), flush=True)
    x, y, *_ = SUITE["distractPmix"][0](64, torch.Generator().manual_seed(0))
    for name, m, syn in (("medium A2Gl", build("A2Gl", VOCAB, OUT, 64), 64 * 64),
                         ("core N1", build_core("N1", VOCAB, OUT, 64), 64 * 8)):
        b = saved_bytes(m, x, y)
        rows.append(dict(probe="memory", impl=name, batch=64, seq_len=x.shape[1], synapse_floats_per_seq=syn,
                         synapse_bytes_per_seq=4 * syn, saved_activation_bytes=b))
        print(name, f"synapses {4 * syn} B/seq, saved activations {b / 2**20:.1f} MiB (B=64, T={x.shape[1]})", flush=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
