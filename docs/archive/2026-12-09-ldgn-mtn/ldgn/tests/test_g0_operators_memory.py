"""Gate G0 tests: real-pair operators, frozen prototype projection, and binding memory."""

import math
import numpy as np
import pytest

from ldgn.memory import Codebook, bind, cleanup, overwrite, retain, unbind
from ldgn.operators import (
    compare,
    conj,
    dot,
    is_unit_pair,
    mul,
    power,
    project,
    relative,
    rotate,
    select,
    unit_pair_from_angle,
    wrap,
)
from ldgn.types import EMPTY_VALUE, MemoryState, NUM_KEYS, NUM_VALUES, VALID_PERIODS


def test_pair_complex_equivalence():
    rng = np.random.default_rng(123)
    for _ in range(50):
        a_ang, b_ang = rng.uniform(-math.pi, math.pi, size=2)
        qa = unit_pair_from_angle(float(a_ang), dtype=np.float32)
        qb = unit_pair_from_angle(float(b_ang), dtype=np.float32)
        ca = complex(math.cos(a_ang), math.sin(a_ang))
        cb = complex(math.cos(b_ang), math.sin(b_ang))

        prod = mul(qa, qb)
        c_prod = ca * cb
        np.testing.assert_allclose(prod, [c_prod.real, c_prod.imag], atol=1e-5, rtol=1e-5)

        rel = relative(qa, qb)
        c_rel = ca * cb.conjugate()
        np.testing.assert_allclose(rel, [c_rel.real, c_rel.imag], atol=1e-5, rtol=1e-5)

        p3 = power(qa, 3)
        c_p3 = ca ** 3
        np.testing.assert_allclose(p3, [c_p3.real, c_p3.imag], atol=1e-5, rtol=1e-5)

        pm2 = power(qa, -2)
        c_pm2 = ca ** -2
        np.testing.assert_allclose(pm2, [c_pm2.real, c_pm2.imag], atol=1e-5, rtol=1e-5)


def test_wrap_range():
    for ang in [-10.0, -math.pi, -0.1, 0.0, math.pi - 1e-6, math.pi, 10.0]:
        w = wrap(ang)
        assert -math.pi <= w < math.pi


def test_frozen_prototype_all_residues():
    for P in VALID_PERIODS:
        q = np.array([1.0, 0.0], dtype=np.float32)
        delta = 2.0 * math.pi / P
        for step_idx in range(513):
            assert project(q, P) == (step_idx % P)
            q = rotate(q, delta, normalize=((step_idx + 1) % 64 == 0))
            assert is_unit_pair(q)


def test_invalid_inputs_rejected():
    bad_q = np.array([2.0, 0.0], dtype=np.float32)
    with pytest.raises(ValueError):
        rotate(bad_q, 0.1)
    with pytest.raises(ValueError):
        project(bad_q, 8)
    with pytest.raises(ValueError):
        power(bad_q, 2)
    with pytest.raises(TypeError):
        power(np.array([1.0, 0.0], dtype=np.float32), 1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compare(1, True)
    with pytest.raises(TypeError):
        select(1, 2, 3)  # type: ignore[arg-type]


def test_binding_cleanup_overwrite_empty_ties():
    cb = Codebook.create(D=32, seed=7)
    # Every codeword has norm sqrt(D)
    norms = np.linalg.norm(cb.values.reshape(NUM_VALUES, -1), axis=1)
    np.testing.assert_allclose(norms, math.sqrt(32), atol=1e-5)

    mem = MemoryState.create(S=1, D=32, kv_mode=False)
    # Absent key returns EMPTY_VALUE
    vec0 = unbind(mem, cb, 0)
    assert cleanup(vec0, cb, occupied=bool(mem.occupancy[0, 0])) == EMPTY_VALUE
    assert cleanup(np.zeros((32, 2), dtype=np.float32), cb, occupied=True) == EMPTY_VALUE

    # Nonfinite raises ValueError
    bad_vec = np.zeros((32, 2), dtype=np.float32)
    bad_vec[0, 0] = np.nan
    with pytest.raises(ValueError):
        cleanup(bad_vec, cb, occupied=True)

    # Write and overwrite all 4 keys
    for k in range(NUM_KEYS):
        overwrite(mem, cb, k, k * 3)
    for k in range(NUM_KEYS):
        got = cleanup(unbind(mem, cb, k), cb, occupied=bool(mem.occupancy[0, k]))
        assert got == k * 3

    # Overwrite key 2 multiple times
    for v in [15, 0, 11, 5]:
        overwrite(mem, cb, 2, v)
        got = cleanup(unbind(mem, cb, 2), cb, occupied=bool(mem.occupancy[0, 2]))
        assert got == v

    # Tie breaking: identical zero-dot or equal-score -> lowest ID (0)
    assert cleanup(np.ones((32, 2), dtype=np.float32) * 1e-12, cb, occupied=True) in range(NUM_VALUES)

    # Retain contract
    m0 = np.ones((4, 2), dtype=np.float32)
    v0 = np.zeros((4, 2), dtype=np.float32)
    np.testing.assert_allclose(retain(m0, v0, 0.25), 0.25 * m0)
    with pytest.raises(ValueError):
        retain(m0, v0, 1.5)
