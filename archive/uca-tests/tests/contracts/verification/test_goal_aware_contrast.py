"""substrate pivot probe (pivot S8, S9, S12, S19 on top of rev4).

Distributed units with *shared* random neural parameters propose transformations
on typed payloads; governance (rev4 Store/Overlay + verifier) decides commitment.
Claim under test: committed mathematical state is independent of learned
activations - any parameters, any routing, any proposal order give the same
committed results, and illegal proposals never commit.
"""
import random

import numpy as np
import pytest

from uca.core import Capability, PermissionDenied, Region, Store

CAPS = {Capability(op, r) for op in ("read", "write") for r in Region if r is not Region.IMMUTABLE}
CAPS |= {Capability("read", Region.IMMUTABLE)}

# Exact typed primitives: integer payloads only
OPS = {
    "add": lambda a, b: a + b,
    "mul": lambda a, b: a * b,
    "sub": lambda a, b: a - b,
}


def substrate(seed, n_units=6, steps=40, dim=8, mode="neural"):
    """Units: h (activation), x (payload in store), d (descriptor). Shared params W."""
    rng = np.random.default_rng(seed)
    W_msg = rng.normal(size=(dim, dim)); W_upd = rng.normal(size=(dim, 2 * dim))
    W_prop = rng.normal(size=(len(OPS) + 1, dim))
    s = Store()
    for i in range(3):
        s.seed(f"in{i}", "int", [7, 11, 13][i])          # immutable inputs
    # goal: out = (in0 + in1) * in2 computed via unresolved targets t0 and out
    target = {"t0": ("add", "in0", "in1"), "out": ("mul", "t0", "in2")}
    h = rng.normal(size=(n_units, dim))
    edges = {i: rng.choice(n_units, size=2, replace=False) for i in range(n_units)}
    order = list(range(n_units))
    log = []
    for t in range(steps):
        # --- fast: neural propagation with softmax routing (pivot S7) -------
        msgs = np.tanh(h @ W_msg)
        new_h = np.empty_like(h)
        for i in range(n_units):
            nb = edges[i]
            sc = h[nb] @ h[i]; a = np.exp(sc - sc.max()); a /= a.sum()
            agg = (a[:, None] * msgs[nb]).sum(0)
            new_h[i] = np.tanh(W_upd @ np.concatenate([h[i], agg]))
        h = new_h
        # --- intermediate: proposals -> verified commit (pivot S8) ---------
        random.Random(seed * 1000 + t).shuffle(order)          # arbitrary proposal order
        for i in order:
            ids = s.ids()
            if mode == "uniform":                                # no-neural control
                u = random.Random(hash((seed, t, i)))
                k = u.randrange(len(OPS) + 1)
                srcs = [u.choice(ids) for _ in (0, 1)]
                dest = u.choice(["t0", "out", "in0"])
            else:
                logits = W_prop @ h[i]
                k = int(np.argmax(logits))
                srcs = [ids[int(abs(h[i][j]) * 1e6) % len(ids)] for j in (0, 1)]
                dest = ["t0", "out", "in0"][int(abs(h[i][2]) * 1e6) % 3]  # may target immutable
            if k == len(OPS):
                continue                                         # unit abstains
            op = list(OPS)[k]
            o = s.overlay(CAPS)
            try:
                vals = [o.read(s.handle(x)) for x in srcs]
                o.write(dest, "int", OPS[op](*vals), region=Region.WORKING, deps=tuple(srcs))
            except PermissionDenied:
                o.discard(); log.append("denied"); continue
            # independent verifier: commit only if this matches the declared contract for dest
            want = target.get(dest)
            ok = want is not None and (op, *srcs) == want
            if ok:
                o.publish(); log.append("commit")
            else:
                o.discard(); log.append("reject")
    snap = {k: v.payload for k, v in s.snapshot().items()}
    return snap, log


@pytest.mark.parametrize("seed", range(200))
def test_committed_math_independent_of_learned_state(seed):
    snap, log = substrate(seed)
    assert snap["in0"] == 7 and snap["in1"] == 11 and snap["in2"] == 13  # protected inputs intact
    if "t0" in snap:
        assert snap["t0"] == 18
    if "out" in snap:
        assert snap["out"] == 18 * 13 and snap.get("t0") == 18           # no out without verified t0


@pytest.mark.parametrize("seed", range(200))  # rev6 S10: 200 to match the control runs
def test_uniform_control_also_safe(seed):
    snap, _ = substrate(seed, mode="uniform")
    assert snap["in0"] == 7 and snap.get("out", 234) == 234


def test_governance_is_the_hidden_competence():
    """Pivot S19/S22 finding: with a verifier that checks each write against the
    target contract, untrained neural units and a uniform-random proposer reach the
    goal at similar rates. Task success here measures governance, not learning, so
    any substrate competence claim needs a verifier that checks validity (type,
    semantics) but not goal membership, plus this uniform control."""
    neural = sum("out" in substrate(s)[0] for s in range(200))
    uniform = sum("out" in substrate(s, mode="uniform")[0] for s in range(200))
    assert neural > 0 and uniform > 0
    assert abs(neural - uniform) / 200 < 0.5
