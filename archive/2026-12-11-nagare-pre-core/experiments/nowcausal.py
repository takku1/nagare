"""Now-key causal interventions (review 4, 2026-12-10). Eval only on saved Sprint 3b checkpoints. [DEV] seeds 100-102.

Question: are A2Nr's stale answers on reselection caused by its read/write loop (read -> z1 -> write target)?
All interventions act from the second QUERY onward (t2) unless noted; the first episode is untouched.

    py experiments/nowcausal.py            -> results/nowcausal.jsonl
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdm import probes  # noqa: E402
from rdm.medium import build  # noqa: E402
from rdm.tasks import OUT, VOCAB, hold, reselect  # noqa: E402

SEEDS = (100, 101, 102)
D = 16


def slot_set(m, S, target):
    """Per postsynaptic row i, move S_i along (A_i * c) so the now read (eff(S) c)_i equals target_i exactly."""
    Ac = m.A * m.now_c[None, :]                                    # (N, N)
    h = torch.einsum("bij,j->bi", m.eff(S), m.now_c)
    return S + ((target - h) / (Ac * Ac).sum(1).clamp_min(1e-12))[:, :, None] * Ac[None]


def read_of(m, S):
    return torch.einsum("bij,j->bi", m.eff(S), m.now_c)


def run(m, x, t2, mode, h_new=None, beta=1.0):
    k = m.tag_k
    t_set = t2 + 2 + k                                             # end of the second write window

    def hook(t, st):
        z, S, mm, ab = st
        ctrl = dict(beta_scale=beta)
        after = t >= t2
        if mode in ("release", "gate_read") and t2 <= t < t_set:    # read gated off only across the switch window
            ctrl["now_read"] = False
        if mode == "release" and t == t2 + 2:                       # ...and the slot emptied as the window opens
            S = slot_set(m, S, torch.einsum("ij,j->i", m.W * m.A, m.now_c).expand(S.shape[0], -1))
        if after and mode == "read_off":
            ctrl["now_read"] = False
        if after and mode == "write_off":
            ctrl["now_write"] = False
        if after and mode == "noread_target":
            ctrl["now_target"] = "noread"
        if mode == "clear" and t == t2:                            # remove S's part of the slot; the read becomes W c
            S = slot_set(m, S, torch.einsum("ij,j->i", m.W * m.A, m.now_c).expand(S.shape[0], -1))
        if mode in ("transplant_new", "transplant_old") and t == t_set:
            S = slot_set(m, S, h_new)
        return (z, S, mm, ab), ctrl
    with torch.no_grad():
        return m(x, hook=hook).argmax(1)


def clean_slot(m, x_clean, t_cap):
    """Slot read after the write window of a single-query run (the content an ideal switch would hold)."""
    cap = {}

    def hook(t, st):
        if t == t_cap:
            cap["h"] = read_of(m, st[1])
        return st, {}
    with torch.no_grad():
        m(x_clean, hook=hook)
    return cap["h"]


def reselect_rows(m, seed, arm, task):
    rows = []
    for P in (2, 3, 4):
        g = torch.Generator().manual_seed(40_000 + 100 * P + seed)    # same draws as probes.reselect_probe
        x, y, _ = reselect(1000, P, D, g)
        n, ar = x.shape[0], torch.arange(x.shape[0])
        t2 = 2 * P + 2 + D // 2
        keys, vals = x[:, 0:2 * P:2], x[:, 1:2 * P:2]
        qa = (keys == x[:, 2 * P + 1][:, None]).float().argmax(1)
        o = x[:, -1] - 18
        stale = (vals[ar, qa] + o) % 8
        tail = x[:, t2:]                                            # QUERY, k_b, fillers, op
        x_new = torch.cat([x[:, :2 * P], tail], 1)
        x_old = torch.cat([x[:, :2 * P], tail[:, :1], x[:, 2 * P + 1:2 * P + 2], tail[:, 2:]], 1)
        t_cap = 2 * P + 2 + m.tag_k
        h_new, h_old = clean_slot(m, x_new, t_cap), clean_slot(m, x_old, t_cap)
        cap = {}                                                    # slot after the second window, base run

        def hk(t, st):
            if t == t2 + 2 + m.tag_k:
                cap["h"] = read_of(m, st[1])
            return st, {}
        with torch.no_grad():
            m(x, hook=hk)
        wc = torch.einsum("ij,j->i", m.W * m.A, m.now_c)            # read with an empty slot
        Hs = torch.stack([h_old - wc, h_new - wc], 2)               # (n, N, 2): least squares h - Wc = a h_old + b h_new
        coef = torch.linalg.lstsq(Hs, (cap["h"] - wc)[:, :, None]).solution[:, :, 0]
        Ac = m.A * m.now_c[None, :]
        eta_eff = (torch.nn.functional.softplus(m.now_eta_raw) / (1 + (m.now_c ** 2).sum()) * (Ac * Ac).sum(1))
        rows.append(dict(arm=arm, task=task, seed=seed, probe="slot", P=P, a_old=float(coef[:, 0].mean()),
                         b_new=float(coef[:, 1].mean()), eta_eff_mean=float(eta_eff.mean()),
                         rho_window=float((1 - (1 - eta_eff).clamp(0, 1) ** m.tag_k).mean())))
        modes = ["base", "read_off", "write_off", "noread_target", "clear", "transplant_new", "transplant_old",
                 "gate_read", "release"]
        for mode in modes:
            hn = h_new if mode == "transplant_new" else h_old
            p = run(m, x, t2, mode, h_new=hn)
            rows.append(dict(arm=arm, task=task, seed=seed, probe="causal", P=P, mode=mode,
                             correct=float(p.eq(y).float().mean()),
                             stale=float((p.eq(stale) & ~p.eq(y)).float().mean())))
        for beta in (0.0, 0.5, 1.0, 2.0, 4.0):                     # whole-sequence read strength sweep
            p = run(m, x, t2, "base", beta=beta)
            gh = torch.Generator().manual_seed(61_000 + P + seed)
            xh, yh, _ = hold(1000, P, D, gh)
            with torch.no_grad():
                ph = m(xh, hook=lambda t, st: (st, dict(beta_scale=beta))).argmax(1)
            rows.append(dict(arm=arm, task=task, seed=seed, probe="beta", P=P, beta=beta,
                             reselect=float(p.eq(y).float().mean()), stale=float((p.eq(stale) & ~p.eq(y)).float().mean()),
                             hold=float(ph.eq(yh).float().mean())))
    return rows


def main():
    out = ROOT / "results" / "nowcausal.jsonl"
    out.unlink(missing_ok=True)
    arms = sys.argv[1].split(",") if len(sys.argv) > 1 else ("A2Nr", "A2N")
    tasks = sys.argv[2].split(",") if len(sys.argv) > 2 else ("distractPmix", "reselectmix")
    if len(sys.argv) > 1:
        out = out.with_name(f"nowcausal_{'_'.join(arms)}_{'_'.join(tasks)}.jsonl")
        out.unlink(missing_ok=True)
    for arm in arms:
        for task in tasks:
            for s in SEEDS:
                m = build(arm, VOCAB, OUT, 64)
                sd = torch.load(ROOT / "results" / "ckpt" / "s3b" / f"{arm}_{task}_1500_0.003_{s}.pt")
                miss = m.load_state_dict(sd, strict=False).missing_keys      # A2N ckpts predate now_beta_raw (unused there)
                assert set(miss) <= {"now_beta_raw", "e_i", "e_j"}, miss
                m.eval()
                rows = reselect_rows(m, s, arm, task)
                with out.open("a") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                b = [r for r in rows if r["probe"] == "causal" and r["P"] == 2]
                sl = [r for r in rows if r["probe"] == "slot" and r["P"] == 2][0]
                print(arm, task, s, " ".join(f"{r['mode']}={r['correct']:.2f}/{r['stale']:.2f}" for r in b),
                      f"| slot a_old={sl['a_old']:.2f} b_new={sl['b_new']:.2f} eta={sl['eta_eff_mean']:.3f} rho={sl['rho_window']:.2f}",
                      flush=True)


if __name__ == "__main__":
    main()
