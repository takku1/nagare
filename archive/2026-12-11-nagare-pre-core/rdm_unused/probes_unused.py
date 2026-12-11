"""Probes removed from nagare/rdm/probes.py on 2026-12-11 (zero callers; basin/latent are Medium-only:
they call model.fast and read w_g / a_star). Copy back into rdm/probes.py to run."""

def tag_margin(model, seed, n=1000, D=16, Ps=(2, 3, 4, 6, 8)):
    """Endpoint accuracy vs P (kept for continuity; `outcomes` and `pointer_swap(P=...)` separate the causes)."""
    rows = []
    for P in Ps:
        g = torch.Generator().manual_seed(20_000 + 100 * P + seed)
        x, y, _ = compose_distract(n, P, D, g)
        rows.append(dict(probe="tag_margin", P=P, D=D, acc=accuracy(model, x, y), pred=TAG_MARGIN_PRED.get(P)))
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
