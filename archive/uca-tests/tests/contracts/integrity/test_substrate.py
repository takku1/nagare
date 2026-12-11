"""Phase 0 gate: typed substrate, handles, protection, transactional overlays (S2, S5.1-5.3, S5.5, S10)."""
import random

import pytest

from uca.core import (Capability, Flag, IntegrityError, PermissionDenied, Region,
                      StaleVersion, Store, Tri, eligible)

ALL = {Capability(op, r) for op in ("read", "write") for r in Region if r is not Region.IMMUTABLE}
ALL |= {Capability("read", Region.IMMUTABLE)}


def flag_fn(p):
    if isinstance(p, int):
        return Flag.EXACT, Flag.EXACT | Flag.SPARSE
    return 0, 0


def mk():
    s = Store(flag_fn)
    s.seed("x", "int", 3)
    s.seed("y", "int", 4, region=Region.COMMITTED, deps=("x",))
    s.seed("z", "int", 7, region=Region.COMMITTED, deps=("y",))
    s._blocks["z"].certs = frozenset({"cert-z"})
    s._blocks["z"].flags |= Flag.CERTIFIED
    s._blocks["z"].known |= Flag.CERTIFIED
    return s


# ---- S5.2 bitwise filtering with known mask -------------------------------
@pytest.mark.parametrize("seed", range(5))
def test_eligible_matches_truth_table(seed):
    rng = random.Random(seed)
    for _ in range(2000):
        f, k, p, m = (rng.getrandbits(8) for _ in range(4))
        m &= ~p
        got = eligible(f & k, k, p, m)  # flags only meaningful where known
        truth_known_false = any(((p >> i) & 1 and (k >> i) & 1 and not (f >> i) & 1) or
                                ((m >> i) & 1 and (k >> i) & 1 and (f >> i) & 1) for i in range(8))
        if truth_known_false:
            assert got is Tri.FALSE
        elif (p | m) & ~k:
            assert got is Tri.UNKNOWN
        else:
            assert got is Tri.TRUE
            assert (f & p) == p and (f & m) == 0  # agrees with S5.2 formula


def test_unknown_is_not_false():
    # EXACT required but unknown => UNKNOWN, never silently FALSE or TRUE
    assert eligible(0, 0, Flag.EXACT, 0) is Tri.UNKNOWN


# ---- handles / versions ---------------------------------------------------
def test_stale_handle_rejected():
    s = mk()
    h = s.handle("y")
    o = s.overlay(ALL)
    o.write("y", "int", 5, deps=("x",))
    o.publish()
    with pytest.raises(StaleVersion):
        s.get(h)


# ---- S5.3 protection ------------------------------------------------------
def test_immutable_never_written():
    s = mk()
    with pytest.raises(PermissionDenied):
        s.overlay(ALL).write("x", "int", 99)


def test_missing_capability_denied():
    s = mk()
    o = s.overlay({Capability("read", Region.IMMUTABLE)})
    with pytest.raises(PermissionDenied):
        o.write("w", "int", 1, region=Region.WORKING)


def test_speculative_writes_invisible_until_publish():
    s = mk()
    o = s.overlay(ALL)
    o.write("y", "int", 100, deps=("x",))
    assert s.get(s.handle("y")).payload == 4
    o.discard()
    assert s.get(s.handle("y")).payload == 4


# ---- S10 transactional publish -------------------------------------------
def test_conflict_rejects_publish():
    s = mk()
    a, b = s.overlay(ALL), s.overlay(ALL)
    a.read(s.handle("y"))
    b.read(s.handle("y"))
    a.write("y", "int", 10, deps=("x",))
    b.write("y", "int", 11, deps=("x",))
    a.publish()
    with pytest.raises(StaleVersion):
        b.publish()
    assert s.get(s.handle("y")).payload == 10


def test_fault_during_preparation_leaves_no_partial_state():
    s = mk()
    before = {k: (v.version, v.payload) for k, v in s.snapshot().items()}
    o = s.overlay(ALL)
    o.write("y", "int", 1, deps=("x",))
    o.write("w", "int", 2, region=Region.WORKING)
    with pytest.raises(IntegrityError):
        o.publish(fault_at=1)
    after = {k: (v.version, v.payload) for k, v in s.snapshot().items()}
    assert before == after and s.epoch == 0


def test_publish_invalidates_dependents_and_revokes_certs():
    s = mk()
    o = s.overlay(ALL)
    o.write("y", "int", 9, deps=("x",))
    affected = o.publish()
    assert affected == {"z"}
    z = s.get(s.handle("z"))
    assert not z.certs and "cert-z" in s.revoked_certs
    assert not (z.flags & Flag.CERTIFIED) and not (z.known & Flag.CERTIFIED)


def test_flags_recomputed_atomically_with_publication():
    s = mk()
    o = s.overlay(ALL)
    o.write("y", "str", "nonint", deps=("x",))
    o.publish()
    y = s.get(s.handle("y"))
    assert y.flags == 0 and y.known == 0  # summary never stale after publish


def test_dependency_union_never_omits():
    s = mk()
    # transitive closure from x must include y and z
    assert s.dependents_closure({"x"}) == {"y", "z"}
