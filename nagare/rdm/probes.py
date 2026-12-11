"""Gating probes for the rebuilt Nagare test suite (theory §4.4-§4.6, §8.1-§8.2).

Every probe takes a trained model and returns plain dicts (one JSON row each). They are measurement only:
interventions use the known task layout and are oracle diagnostics, never mechanisms.

    tag_margin(model, seed)      accuracy vs number of stored pairs P at D = 16, against the §4.4 prediction
    pointer_swap(model, seed)    swap the post-retrieval increment I from an episode that queried the other key
    basin(model, seed)           input-free settling with S frozen: convergence, spectral radius, perturbation return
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
def tag_margin(model, seed, n=1000, D=16, Ps=(2, 3, 4, 6, 8)):
    """Endpoint accuracy vs P (kept for continuity; `outcomes` and `pointer_swap(P=...)` separate the causes)."""
    rows = []
    for P in Ps:
        g = torch.Generator().manual_seed(20_000 + 100 * P + seed)
        x, y, _ = compose_distract(n, P, D, g)
        rows.append(dict(probe="tag_margin", P=P, D=D, acc=accuracy(model, x, y), pred=TAG_MARGIN_PRED.get(P)))
    return rows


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


def pathway(model, seed, n=1000, D=16, P=2):
    """Key-side vs value-side decomposition of the post-retrieval increment I. Edge (i, j) carries pre j -> post i.
    I_key = (I P_K) o A: the part of I that reads presynaptic activity in the span of the key-step states.
    I_val = (P_V I) o A: the part that writes postsynaptic activity in the span of the value-step states.
    Each is removed alone; a random subspace of the same rank is the control."""
    from .tasks import hold
    g = torch.Generator().manual_seed(75_000 + seed)
    x, y, _ = hold(n, P, D, g)
    ar, keys, vals, q, ret = _layout(x, P)
    op = ret + D
    o = x[:, -1] - 18
    y_other = (vals[ar, (q + 1) % P] + o) % 8
    kst = tuple(2 * j + 1 for j in range(P)); vst = tuple(2 * j + 2 for j in range(P))
    dst = tuple(range(ret + 1, op + 1))
    _, c1 = _run(model, x, op, ret, capture=tuple(sorted(set((op,) + kst + vst + dst))))
    _, c0 = _run(model, x, op, ret, capture=(op,), write_off_after_ret=True)
    I = c1[op][1] - c0[op][1]
    def proj(Z):                                            # Z: (n, N, r) -> projector (n, N, N)
        Q, _ = torch.linalg.qr(Z)
        return Q @ Q.transpose(1, 2)
    PK = proj(torch.stack([c1[t][0] for t in kst], 2)); PV = proj(torch.stack([c1[t][0] for t in vst], 2))
    gr = torch.Generator().manual_seed(76_000 + seed)
    PR = proj(torch.randn(n, model.N, P, generator=gr))
    A = model.A
    PD = proj(torch.stack([c1[t][0] for t in dst], 2))                       # states seen after retrieval
    PO = proj(c1[op][0][:, :, None])                                           # the state the operator step reads
    PRD = proj(torch.randn(n, model.N, len(dst), generator=gr))
    parts = {"I_key_pre": (I @ PK) * A, "I_val_post": (PV @ I) * A, "I_rand_pre": (I @ PR) * A, "I_rand_post": (PR @ I) * A,
             "I_hold_pre": (I @ PD) * A, "I_randD_pre": (I @ PRD) * A, "I_op_pre": (I @ PO) * A}
    rows = []
    for name, comp in [("none", torch.zeros_like(I))] + list(parts.items()):
        p, _ = _run(model, x, op, ret, write_off_after_ret=True, replace={op: c0[op][1] + I - comp})
        rows.append(dict(probe="pathway", cond="remove_" + name, follow=float(p.eq(y).float().mean()),
                         other=float(p.eq(y_other).float().mean()),
                         energy_share=float((comp.flatten(1).norm(dim=1) ** 2 / (I.flatten(1).norm(dim=1) ** 2 + 1e-12)).mean())))
    return rows


def latent(model, seed, n=1000, P=2, D=16, settle=(0, 8, 40)):
    """Memory vs expression (review 2026-12-10; cf. impulse-response decoding, Wolff et al. 2017).
    After retrieval and D distractors, K input-free (NULL) steps run with full plastic dynamics, then:
      op       the operator token, content-neutral (it does not name the item): the trained readout
      requery  QUERY, key, op: the item is asked for again
    and interventions just before the final operator: zero z; reset m and abar; restore S to its pre-retrieval value
    (decayed), i.e. remove everything written after retrieval. Linear probes (ridge, held-out half) read the queried
    value from z and from S's live edges at the end of settling: decodable is not the same as used."""
    from .tasks import NULL, hold
    rows = []
    for K in settle:
        g = torch.Generator().manual_seed(85_000 + 100 * K + seed)
        x0, y, _ = hold(n, P, D, g)
        ar, keys, vals, q, ret = _layout(x0, P)
        op_tok, key = x0[:, -1:], x0[:, 2 * P + 1:2 * P + 2]
        body = torch.cat([x0[:, :-1], torch.full((n, K), NULL)], 1)
        T = body.shape[1]
        x_op = torch.cat([body, op_tok], 1)
        x_rq = torch.cat([body, torch.full((n, 1), 17), key, op_tok], 1)
        base = {}
        def cap(t, st):
            if t == T:
                base["z"], base["S"] = st[0].clone(), st[1].clone()
            if t == ret:
                base["Sret"] = st[1].clone()
            return st, {}
        with torch.no_grad():
            acc_op = float(model(x_op, hook=cap).argmax(1).eq(y).float().mean())
            acc_rq = float(model(x_rq).argmax(1).eq(y).float().mean())
        lam = torch.sigmoid(model.lam_raw).detach()[None, :, None]
        def interv(kind):
            def h(t, st):
                z, S, m, ab = st
                if t == T:
                    if kind == "zero_z": z = torch.zeros_like(z)
                    if kind == "reset_m":
                        _, _, m0, ab0 = model.init_state(z.shape[0]); m, ab = m0, ab0
                    if kind == "S_pre_retrieval": S = lam ** (T - ret) * base["Sret"]
                return (z, S, m, ab), {}
            return h
        r = dict(probe="latent", P=P, D=D, K=K, op=acc_op, requery=acc_rq)
        with torch.no_grad():
            for kind in ("zero_z", "reset_m", "S_pre_retrieval"):
                r[kind] = float(model(x_op, hook=interv(kind)).argmax(1).eq(y).float().mean())
        v = vals[ar, q]
        for name, F in (("z", base["z"]), ("S", base["S"][:, model.A > 0])):
            h = n // 2
            Y = torch.nn.functional.one_hot(v, 8).float()
            Xtr = torch.cat([F[:h], torch.ones(h, 1)], 1)
            Wr = torch.linalg.solve(Xtr.T @ Xtr + 1e-1 * torch.eye(Xtr.shape[1]), Xtr.T @ Y[:h])
            pred = (torch.cat([F[h:], torch.ones(n - h, 1)], 1) @ Wr).argmax(1)
            r["probe_" + name] = float(pred.eq(v[h:]).float().mean())
        rows.append(r)
    return rows


# -- basin test (§4.5) --------------------------------------------------------------------------------
def basin(model, seed, n=64, settle=40, radii=(0.1, 0.3, 1.0), P=2):
    """Binding(2) episode, then `settle` input-free steps with S and m frozen. Basin evidence needs both a spectral
    radius < 1 of dPhi/dz at the settled state and perturbations that return to the same decoded item."""
    g = torch.Generator().manual_seed(80_000 + seed)
    x, y, *_ = binding_graded(n, P, g)
    T = x.shape[1]
    frozen = {}
    def hook(t, st):
        if t >= T:
            frozen.setdefault("S", st[1]); frozen.setdefault("ab", st[3])
            return st, {"write": False, "decay": False}
        return st, {}
    with torch.no_grad():
        y1 = model(x).argmax(1)                                         # trained readout time (think = 1)
        _, st = model(x, return_state=True, hook=hook, think=settle)
        _, st_prev = model(x, return_state=True, hook=hook, think=settle - 1)
    acc_readout = float(y1.eq(y).float().mean())
    if acc_readout < 0.5:      # the decoder does not read the item here (e.g. a distract-trained model): no basin test
        return [dict(probe="basin", valid=False, acc_readout=acc_readout)]
    z_star, S, ab = st[0], st[1], st[3]
    step_change = float((z_star - st_prev[0]).norm(dim=1).mean())
    dec_star = model.out(z_star).argmax(1)
    gain = torch.exp(model.w_g * (ab - model.a_star)) if model.gate != "none" else 1.0
    zero = torch.zeros(model.N)
    radii_rows = []
    rho = []
    for i in range(min(n, 32)):
        gi = gain[i] if torch.is_tensor(gain) else gain
        f = lambda z, i=i, gi=gi: model.fast(z[None], zero[None], S[i:i + 1], gi)[0]
        J = torch.autograd.functional.jacobian(f, z_star[i])
        rho.append(float(torch.linalg.eigvals(J).abs().max()))
    gp = torch.Generator().manual_seed(90_000 + seed)
    for r in radii:
        noise = torch.randn(z_star.shape, generator=gp)
        z = z_star + r * noise / noise.norm(dim=1, keepdim=True) * z_star.norm(dim=1, keepdim=True).clamp(min=1e-3)
        with torch.no_grad():
            for _ in range(settle):
                z = model.fast(z, torch.zeros_like(z), S, gain if torch.is_tensor(gain) else gain)
        radii_rows.append(dict(probe="basin", r=r, return_rate=float(model.out(z).argmax(1).eq(dec_star).float().mean())))
    from .tasks import NULL
    key = x[:, -1:]
    tail = {"settle40": torch.full((n, settle), NULL)}
    tail["ping"] = torch.cat([tail["settle40"], torch.full((n, 1), 16)], 1)
    tail["requery"] = torch.cat([tail["settle40"], torch.full((n, 1), 17), key], 1)
    full = {}
    with torch.no_grad():
        for k_, tl in tail.items():
            full["full_" + k_] = float(model(torch.cat([x, tl], 1)).argmax(1).eq(y).float().mean())
    return [dict(probe="basin", valid=True, P=P, acc_readout=acc_readout, **full, acc_settled=float(dec_star.eq(y).float().mean()),
                 step_change=step_change, rho_mean=sum(rho) / len(rho), rho_max=max(rho),
                 frac_contracting=sum(v < 1 for v in rho) / len(rho))] + radii_rows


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
