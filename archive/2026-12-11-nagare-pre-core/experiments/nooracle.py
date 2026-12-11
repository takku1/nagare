"""No-oracle pipeline (Sprint 4): learned now-gate, oracle faded out during phase 1, then a reselection phase.
Phase 1: oracle-faded training on distractPmix (g = (1-f) oracle + f learned, f: 0 -> 1 over 60%), eval with no oracle.
Phase 2: fine-tune on reselectmix with the learned gate only (no oracle at all), eval.
Probes after each phase: selection P = 2/3/4, reselection P = 2/3/4, presence (slot transplant, reselection P = 2).
[DEV] seeds 100-102. One (arm, seed) per process:

    py experiments/nooracle.py A2Nrl 100 2500 2000      -> results/nooracle.jsonl, results/ckpt/s4/
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdm import probes  # noqa: E402
from rdm.medium import build  # noqa: E402
from rdm.tasks import OUT, VOCAB, reselect  # noqa: E402
from experiments.oraclefade import train_fade  # noqa: E402
from experiments.nowcausal import clean_slot, slot_set  # noqa: E402


def presence(m, s, P=2, D=16):
    """Transplant the single-query slot of the new vs the old item at the end of the second window; the gate is
    learned, so the window end is taken at the same offset as the oracle protocol (t2 + 2 + k)."""
    g = torch.Generator().manual_seed(40_000 + 100 * P + s)
    x, y, _ = reselect(1000, P, D, g)
    ar = torch.arange(x.shape[0]); t2 = 2 * P + 2 + D // 2; k = m.tag_k
    keys, vals = x[:, 0:2 * P:2], x[:, 1:2 * P:2]
    qa = (keys == x[:, 2 * P + 1][:, None]).float().argmax(1)
    stale = (vals[ar, qa] + x[:, -1] - 18) % 8
    tail = x[:, t2:]
    x_new = torch.cat([x[:, :2 * P], tail], 1)
    x_old = torch.cat([x[:, :2 * P], tail[:, :1], x[:, 2 * P + 1:2 * P + 2], tail[:, 2:]], 1)
    out = {}
    for name, xc in (("new", x_new), ("old", x_old)):
        h = clean_slot(m, xc, 2 * P + 2 + k)
        hook = lambda t, st, h=h: ((st[0], slot_set(m, st[1], h), st[2], st[3]) if t == t2 + 2 + k else st, {})
        with torch.no_grad():
            p = m(x, hook=hook).argmax(1)
        out[name] = (float(p.eq(y).float().mean()), float((p.eq(stale) & ~p.eq(y)).float().mean()))
    return dict(probe="presence", P=P, tp_new_correct=out["new"][0], tp_old_stale=out["old"][1])


def evaluate(m, s):
    m.eval()
    r = probes.outcomes(m, s, Ps=(2, 3, 4, 6, 8), Ds=(16,)) + probes.reselect_probe(m, s)
    return r + ([presence(m, s)] if m.now != "none" else [dict(probe="presence", P=2, tp_new_correct=float("nan"),
                                                                  tp_old_stale=float("nan"))])


def main():
    arm, s, st1, st2 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    fade = not (len(sys.argv) > 5 and sys.argv[5] == "nofade")     # control: same schedule, gate learned from step 0
    tag = "fade" if fade else "nofade"
    ck = ROOT / "results" / "ckpt" / "s4"; ck.mkdir(parents=True, exist_ok=True)
    out = ROOT / "results" / "nooracle.jsonl"
    t0 = time.time()
    m = build(arm, VOCAB, OUT, 64)
    if fade and m.now == "learned":
        train_fade(m, "distractPmix", st1, s)
    else:                                                           # A2 (no gate) and the no-fade control
        probes.train(m, "distractPmix", st1, s)
        tag = "nofade" if m.now == "learned" else "plain"
    torch.save(m.state_dict(), ck / f"{arm}_{tag}_{st1}_{s}.pt")
    rows = [dict(phase=1, **r) for r in evaluate(m, s)]
    m.train()
    probes.train(m, "reselectmix", st2, s + 7, lr=1e-3)            # learned gate only: now_fade is None
    torch.save(m.state_dict(), ck / f"{arm}_{tag}_{st1}_resel_{st2}_{s}.pt")
    rows += [dict(phase=2, **r) for r in evaluate(m, s)]
    with out.open("a") as f:
        for r in rows:
            f.write(json.dumps(dict(arm=arm, seed=s, st1=st1, st2=st2, schedule=tag, **r)) + "\n")
    for ph in (1, 2):
        sel = [r for r in rows if r["phase"] == ph and r["probe"] == "outcomes"]
        rs = [r for r in rows if r["phase"] == ph and r["probe"] == "reselect"]
        pr = [r for r in rows if r["phase"] == ph and r["probe"] == "presence"][0]
        print(arm, tag, s, f"phase{ph}", "sel", " ".join(f"{r['selection']:.2f}" for r in sel),
              "| resel", " ".join(f"{r['correct']:.2f}/{r['stale']:.2f}" for r in rs),
              f"| presence new {pr['tp_new_correct']:.2f} old-stale {pr['tp_old_stale']:.2f}", flush=True)
    print(f"done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
