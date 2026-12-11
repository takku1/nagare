"""Gating probes for the rebuilt Nagare test suite (theory §4.4-§4.6, §8.1-§8.2).

Every probe takes a trained model and returns plain dicts (one JSON row each). They are measurement only:
interventions use the known task layout and are oracle diagnostics, never mechanisms.

    pointer_swap(model, seed)    swap the post-retrieval increment I from an episode that queried the other key
    compute(model, T)            effective params, state reals, FLOPs per step, wall-clock per step
"""
from __future__ import annotations

import math
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from .tasks import SUITE, compose_distract
from .tasks_base import OP0 as OP0_
from .tasks_base import binding_graded

# §4.4 tag-margin model, calibrated on A2's two-pair split (delta ~ 0.72)
TAG_MARGIN_PRED = {2: 0.70, 3: 0.55, 4: 0.46, 6: 0.36, 8: 0.30}


@torch.no_grad()
def accuracy(model, x, y, hook=None):
    y_hat = model(x) if hook is None else model(x, hook=hook)
    return float(y_hat.argmax(1).eq(y).float().mean())


def train(model, task, steps, seed, lr=3e-3, batch=64, log_every=0):
    """Plain training loop shared by every mode. Returns (losses[first 50 mean, last 50 mean], seconds)."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    fn = SUITE[task][0]
    losses, t0 = [], time.time()
    for i in range(steps):
        x, y, *_ = fn(batch, g)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if log_every and (i + 1) % log_every == 0:
            print(f"  step {i + 1}: loss {sum(losses[-log_every:]) / log_every:.3f}", flush=True)
    k = min(50, max(1, steps // 4))
    return dict(loss_first=sum(losses[:k]) / k, loss_last=sum(losses[-k:]) / k, sec=time.time() - t0)


def eval_task(model, task, seed, n=1000):
    g = torch.Generator().manual_seed(10_000 + seed)
    x, y, *_ = SUITE[task][1](n, g)
    return accuracy(model, x, y)


# -- tag margin (§4.4) ------------------------------------------------------------------------------


# -- pointer swap (§4.4) -----------------------------------------------------------------------------
def _run(model, x, op, ret, capture=(), write_off_after_ret=False, replace=None):
    caps = {}
    def hook(t, st):
        z, S, m, ab = st
        ctrl = {}
        if write_off_after_ret and t >= ret:
            ctrl["write"] = False
        if replace is not None and t in replace:
            S = replace[t]
        if t in capture:
            caps[t] = (z.clone(), S.clone())
        return (z, S, m, ab), ctrl
    with torch.no_grad():
        p = model(x, hook=hook).argmax(1)
    return p, caps


def _layout(x, P):
    """Positions for compose_distract/hold episodes: queried pair index q, its value, retrieval step, key step."""
    n = x.shape[0]
    ar = torch.arange(n)
    keys, vals = x[:, 0:2 * P:2], x[:, 1:2 * P:2]
    q = (keys == x[:, 2 * P + 1:2 * P + 2]).float().argmax(1)
    return ar, keys, vals, q, 2 * P + 2


def pointer_swap(model, seed, n=1000, D=16, P=2, fill=("blank", "value")):
    """Distract(D) with P pairs. Donor C has the same pairs but queries a different (random) key. At the operator, A runs
    with S_A(op) - I_A + I_C. Pointer: answers follow C. Reports identity, swap, no-I, I sparsity, out-of-store rates."""
    from .tasks import hold
    g = torch.Generator().manual_seed(70_000 + 100 * P + seed)
    xa, ya, _ = hold(n, P, D, g, fill)
    ar, keys, vals, q, ret = _layout(xa, P)
    op = ret + D
    o = xa[:, -1] - 18
    qc = (q + 1 + torch.randint(0, P - 1, (n,), generator=g)) % P
    xc = xa.clone(); xc[:, 2 * P + 1] = keys[ar, qc]
    yc = (vals[ar, qc] + o) % 8
    stored = (vals + o[:, None]) % 8                                   # every stored answer, (n, P)
    _, ca = _run(model, xa, op, ret, capture=(op,)); _, cc = _run(model, xc, op, ret, capture=(op,))
    _, ca0 = _run(model, xa, op, ret, capture=(op,), write_off_after_ret=True)
    _, cc0 = _run(model, xc, op, ret, capture=(op,), write_off_after_ret=True)
    Ia, Ic = ca[op][1] - ca0[op][1], cc[op][1] - cc0[op][1]
    def stats(p):
        ins = (p[:, None] == stored).any(1)
        return dict(follow_A=float(p.eq(ya).float().mean()), follow_C=float(p.eq(yc).float().mean()),
                    out_of_store=float((~ins).float().mean()))
    with torch.no_grad():
        p0 = model(xa).argmax(1)
    rows = [dict(probe="pointer_swap", P=P, D=D, cond="intact", **stats(p0))]
    for name, S in {"identity": ca0[op][1] + Ia, "swap_I_from_C": ca0[op][1] + Ic, "no_I": ca0[op][1]}.items():
        p, _ = _run(model, xa, op, ret, write_off_after_ret=True, replace={op: S})
        rows.append(dict(probe="pointer_swap", P=P, D=D, cond=name, **stats(p)))
    live = model.A > 0
    E = Ia[:, live].pow(2)
    E = E / (E.sum(1, keepdim=True) + 1e-12)
    rows.append(dict(probe="pointer_swap", P=P, D=D, cond="I_sparsity",
                     participation=float((1 / (E.pow(2).sum(1) + 1e-12)).mean()), live_edges=int(live.sum())))
    return rows


def outcomes(model, seed, n=1000, Ps=(2, 3, 4, 6, 8), Ds=(0, 16)):
    """Four capabilities, measured apart (review 2026-12-10): at each P and D the full answer distribution.
    correct; stored_other (the answer of another stored pair: a selection error); out_of_store (no stored pair:
    a storage/addressing or operator error). selection = correct / (correct + stored_other). D = 0 is direct retrieval."""
    from .tasks import hold
    rows = []
    for P in Ps:
        for D in Ds:
            g = torch.Generator().manual_seed(30_000 + 100 * P + D + seed)
            x, y, _ = hold(n, P, D, g)
            ar, keys, vals, q, _ = _layout(x, P)
            o = x[:, -1] - 18
            stored = (vals + o[:, None]) % 8
            with torch.no_grad():
                p = model(x).argmax(1)
            c = p.eq(y)
            ins = (p[:, None] == stored).any(1)
            so = ins & ~c
            rows.append(dict(probe="outcomes", P=P, D=D, correct=float(c.float().mean()),
                             stored_other=float(so.float().mean()), out_of_store=float((~ins).float().mean()),
                             selection=float(c.sum() / max(1, int((c | so).sum()))),
                             chance_stored_other=(P - 1) / 8))
    return rows


def reselect_probe(model, seed, n=1000, Ps=(2, 3, 4), D=16):
    """Release and reselection without resetting S. correct = second key's answer; stale = first key's answer;
    other = another stored pair; out_of_store. Then preservation: the unselected pairs still answer a fresh query."""
    from .tasks import reselect
    rows = []
    for P in Ps:
        g = torch.Generator().manual_seed(40_000 + 100 * P + seed)
        x, y, _ = reselect(n, P, D, g)
        ar = torch.arange(n)
        keys, vals = x[:, 0:2 * P:2], x[:, 1:2 * P:2]
        ka = x[:, 2 * P + 1]
        qa = (keys == ka[:, None]).float().argmax(1)
        o = x[:, -1] - 18
        stale = (vals[ar, qa] + o) % 8
        stored = (vals + o[:, None]) % 8
        with torch.no_grad():
            p = model(x).argmax(1)
        c, st = p.eq(y), p.eq(stale) & ~p.eq(y)
        ins = (p[:, None] == stored).any(1)
        rows.append(dict(probe="reselect", P=P, D=D, correct=float(c.float().mean()), stale=float(st.float().mean()),
                         other_stored=float((ins & ~c & ~st).float().mean()), out_of_store=float((~ins).float().mean())))
    return rows


def presence(model, seed, n=1000, P=2, D=16):
    """Causal presence of the now-key slot on reselection (theory §9 functional ladder). At the end of the second
    write window, transplant the slot a single-query run of the NEW item (or the OLD item) would hold.
    tp_new_correct high = the answer follows the slot's content; tp_old_stale high = so does the stale answer.
    Needs model.slot / model.slot_set (rdm.core.Nagare, rdm.medium.Medium with a now-key)."""
    from .tasks import reselect
    if getattr(model, "now", "none") == "none":
        return [dict(probe="presence", P=P, tp_new_correct=float("nan"), tp_old_stale=float("nan"))]
    g = torch.Generator().manual_seed(40_000 + 100 * P + seed)
    x, y, _ = reselect(n, P, D, g)
    ar = torch.arange(n)
    t2 = 2 * P + 2 + D // 2
    t_set = t2 + 2 + model.tag_k
    keys, vals = x[:, 0:2 * P:2], x[:, 1:2 * P:2]
    qa = (keys == x[:, 2 * P + 1][:, None]).float().argmax(1)
    stale = (vals[ar, qa] + x[:, -1] - 18) % 8
    tail = x[:, t2:]
    single = {"new": torch.cat([x[:, :2 * P], tail], 1),
              "old": torch.cat([x[:, :2 * P], tail[:, :1], x[:, 2 * P + 1:2 * P + 2], tail[:, 2:]], 1)}
    out = {}
    for name, xc in single.items():
        cap = {}

        def grab(t, st, cap=cap):
            if t == 2 * P + 2 + model.tag_k:
                cap["h"] = model.slot(st[1])
            return st, {}
        with torch.no_grad():
            model(xc, hook=grab)

        def put(t, st, h=cap["h"]):
            if t == t_set:
                st = (st[0], model.slot_set(st[1], h), st[2], st[3])
            return st, {}
        with torch.no_grad():
            p = model(x, hook=put).argmax(1)
        out[name] = (float(p.eq(y).float().mean()), float((p.eq(stale) & ~p.eq(y)).float().mean()))
    return [dict(probe="presence", P=P, tp_new_correct=out["new"][0], tp_old_stale=out["old"][1])]


def intermediate_transplant(model, seed, n=2000):
    """Is the intermediate a(v) a reusable representation? On bindperm2g (trained operator pairs), at the step that
    reads op_b, replace the recipient's carrier with a donor's. The only input left is op_b, so a reusable code gives
    b_R(int_D). Carriers: full state (z, S), z only, slot only (now-key arms). Reported:
      diff_*   donor intermediate differs: follow_donor = b_R(int_D), follow_recipient = b_R(int_R)
               split by whether the cross pair (a_D, b_R) is a trained pair or a held-out pair
      same_acc donor has the SAME intermediate via a different (v, a): accuracy after the swap (history invariance)
      reset_acc carrier zeroed at that step (does the answer need it?)  ; intact accuracy for reference."""
    from .tasks import HELD, bindperm2
    from .tasks_base import PERMS
    g = torch.Generator().manual_seed(77_000 + seed)
    x, y, _ = bindperm2(n, 2, g, False)
    ar = torch.arange(n)
    keys, vals = x[:, 0:4:2], x[:, 1:4:2]
    v = vals[ar, (keys == x[:, 5][:, None]).float().argmax(1)]
    T = x.shape[1]
    a, b = x[:, T - 6] - OP0_, x[:, T - 1] - OP0_
    mid = PERMS[a, v]
    cap = {}

    def grab(t, st):
        if t == T - 1:
            cap["st"] = st
        return st, {}
    with torch.no_grad():
        intact = model(x, hook=grab).argmax(1)
    donor_state = cap["st"]
    gd = torch.Generator().manual_seed(78_000 + seed)
    perm = torch.randperm(n, generator=gd)
    same = torch.full((n,), -1, dtype=torch.long)
    for i in range(n):                          # a donor with the same intermediate but another history
        c = ((mid == mid[i]) & ((v != v[i]) | (a != a[i]))).nonzero().squeeze(1)
        if len(c):
            same[i] = c[int(torch.randint(0, len(c), (1,), generator=gd))]
    # full = every per-sequence state the model carries: z, S and (input-keyed arms) the previous drive d_{t-1}
    carriers = ["full", "z"] + (["slot"] if getattr(model, "now", "none") != "none" else [])

    def run(idx, carrier, zero=False):
        zD, SD = donor_state[0][idx], donor_state[1][idx]
        dD = donor_state[2][idx] if torch.is_tensor(donor_state[2]) else None   # previous drive (input key)

        def put(t, st):
            if t == T - 1:
                z, S = st[0], st[1]
                if carrier == "full":
                    z, S = (torch.zeros_like(z), torch.zeros_like(S)) if zero else (zD, SD)
                elif carrier == "z":
                    z = torch.zeros_like(z) if zero else zD
                else:
                    tgt = torch.zeros_like(z) if zero else model.slot(SD)
                    S = model.slot_set(S, tgt)
                dp = st[2]
                if carrier == "full" and torch.is_tensor(dp):
                    dp = torch.zeros_like(dp) if zero else dD
                st = (z, S, dp, st[3])
            return st, {}
        with torch.no_grad():
            return model(x, hook=put).argmax(1)

    rows = []
    held_cross = torch.tensor([(int(i), int(j)) in HELD for i, j in zip(a[perm], b)])
    diff = mid[perm] != mid
    ok = same >= 0
    for c in carriers:
        p = run(perm, c)
        fd, fr = p.eq(PERMS[b, mid[perm]]), p.eq(y)
        r = dict(probe="intermediate_transplant", carrier=c, intact_acc=float(intact.eq(y).float().mean()))
        for name, mask in (("trained", diff & ~held_cross), ("heldcross", diff & held_cross)):
            r[f"diff_{name}_follow_donor"] = float(fd[mask].float().mean())
            r[f"diff_{name}_follow_recipient"] = float(fr[mask].float().mean())
            r[f"diff_{name}_n"] = int(mask.sum())
        ps = run(same.clamp_min(0), c)
        r["same_acc"] = float(ps[ok].eq(y[ok]).float().mean())
        r["reset_acc"] = float(run(perm, c, zero=True).eq(y).float().mean())
        rows.append(r)
    return rows


def composition(model, seed, n=1000):
    """bindpermg in distribution and on held-out operator pairs (4 input-free steps before the operators)."""
    rows = []
    for held in (False, True):
        x, y, _ = SUITE["bindpermg"][int(held)](n, torch.Generator().manual_seed(65_000 + seed + held))
        rows.append(dict(probe="composition", held_out=held, acc=accuracy(model, x, y)))
    return rows






# -- basin test (§4.5) --------------------------------------------------------------------------------


# -- compute (§8.1 matching rule) ---------------------------------------------------------------------
def compute(model, task="distract16", batch=64):
    g = torch.Generator().manual_seed(0)
    x, *_ = SUITE[task][0](batch, g)
    steps = x.shape[1] + getattr(model, "think", 1)
    with torch.no_grad():
        fc = FlopCounterMode(display=False)
        with fc:
            model(x[:1])
        flops = fc.get_total_flops() / steps
        model(x)                                                        # warm-up
        t0 = time.perf_counter()
        for _ in range(3):
            model(x)
        wall = (time.perf_counter() - t0) / 3 / steps
    eff = model.effective_params() if hasattr(model, "effective_params") else sum(p.numel() for p in model.parameters())
    if hasattr(model, "state_reals"):
        sr = model.state_reals()
    else:
        sr = model.N * (1 + (2 if model.gate != "none" else 0)) + (int(model.A.sum()) if model.write != "none" else 0)
    return [dict(probe="compute", eff_params=eff, state_reals=sr, flops_per_step=flops,
                 wall_ms_per_step_b64=1000 * wall, state_bytes_per_seq=4 * sr)]
