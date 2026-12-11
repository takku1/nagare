"""Rev8: exact backward obligation construction (spec Section 51)."""
import random

import pytest

from uca import backward as B
from uca import fabric as F

PV = {k: F.pvar(i) for i, k in enumerate(F.INPUTS)}


def chain(r, d):
    p = F.POPS[r.choice(F.OPN)](PV[r.choice(F.INPUTS)], PV[r.choice(F.INPUTS)])
    for _ in range(d - 1):
        op, x = r.choice(F.OPN), PV[r.choice(F.INPUTS)]
        p = F.POPS[op](p, x) if r.random() < 0.5 else F.POPS[op](x, p)
    return p


def replay(der):
    vals = {}
    cur = None
    for st in der:
        if st[0] == "leaf":
            cur = PV[st[1]]
        elif len(st) == 3 and st[1] in F.INPUTS and st[2] in F.INPUTS and cur is None:
            cur = F.POPS[st[0]](PV[st[1]], PV[st[2]])
        else:
            op, x, pos = st
            cur = F.POPS[op](cur, PV[x]) if pos == 0 else F.POPS[op](PV[x], cur)
    return cur


@pytest.mark.parametrize("depth", [2, 3])
def test_chains_complete_and_sound(depth):
    r = random.Random(depth)
    for _ in range(300):
        g = chain(r, depth)
        der, checks = B.decompose(g, depth=depth)
        assert der is not None and checks > 0
        assert replay(der) == g


def test_depth2_actions_verify_through_contract():
    r = random.Random(9)
    for _ in range(500):
        t = F.sample_task(r, F.all_combos())
        t0, out = B.to_actions(B.decompose(t.goal_poly())[0])
        P = dict(PV)
        if t0:
            P["t0"] = F._poly_of(t0, P, {})
        assert F._poly_of(out, P, {}) == t.goal_poly()


def test_division_is_exact_or_refused():
    g = F.POPS["add"](PV["in0"], PV["in1"])
    assert B.pdiv_var(g, 0) is None
    m = F.POPS["mul"](PV["in0"], PV["in1"])
    assert B.pdiv_var(m, 0) == PV["in1"]


def test_composite_split_is_reported_not_faked():
    """(in0+in1)*(in1+in2) has no input-operand outer step: construction must
    return None rather than an incorrect derivation."""
    g = F.pmul(F.padd(PV["in0"], PV["in1"]), F.padd(PV["in1"], PV["in2"]))
    der, _ = B.decompose(g, depth=3)
    assert der is None or replay(der) == g


def test_r8b_verifier_exact_on_large_powers():
    """Regression: numpy product coerced 2**63..2**64 values to float and rejected correct constructions."""
    import random
    from uca import synth as S
    e = ('mul', ('mul', ('sub', 'in1', 'in3'), ('sub', 'in1', 'in3')), ('mul', ('mul', 'in1', 'in1'), ('add', 'in2', 'in0')))
    G = S.poly_of(e)
    assert all(S.verify(e, G, random.Random(t)) for t in range(300))
    wrong = ('add', e, 'in0')
    assert not S.verify(wrong, G, random.Random(0))
