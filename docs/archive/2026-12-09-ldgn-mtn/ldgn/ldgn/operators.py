"""Pure real-pair and integer operators for LDGN 2.1."""

from __future__ import annotations

import math
from typing import TypeVar
import numpy as np

T = TypeVar("T")


def check_finite(arr: np.ndarray) -> bool:
    """Return True iff all elements of arr are finite."""
    return bool(np.all(np.isfinite(arr)))


def is_unit_pair(q: np.ndarray, atol: float = 1e-3) -> bool:
    """Return True iff q has shape (2,), is finite, and has unit norm within atol."""
    if q.shape != (2,) or not check_finite(q):
        return False
    norm = float(math.hypot(float(q[0]), float(q[1])))
    return abs(norm - 1.0) <= atol


def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Real-pair complex multiplication: (xu - yv, xv + yu) on last axis of size 2."""
    x = a[..., 0]
    y = a[..., 1]
    u = b[..., 0]
    v = b[..., 1]
    out = np.empty(np.broadcast_shapes(a.shape, b.shape), dtype=a.dtype)
    out[..., 0] = x * u - y * v
    out[..., 1] = x * v + y * u
    return out


def conj(a: np.ndarray) -> np.ndarray:
    """Real-pair conjugate: (x, -y)."""
    out = a.copy()
    out[..., 1] = -out[..., 1]
    return out


def dot(z: np.ndarray, w: np.ndarray) -> float:
    """Real-pair inner product: sum_d (z[d,0]*w[d,0] + z[d,1]*w[d,1])."""
    return float(np.sum(z[..., 0] * w[..., 0] + z[..., 1] * w[..., 1]))


def wrap(theta: float) -> float:
    """Wrap angle to [-pi, pi)."""
    return ((theta + math.pi) % (2.0 * math.pi)) - math.pi


def unit_pair_from_angle(theta: float, dtype: np.dtype = np.float32) -> np.ndarray:
    """Construct unit real pair (cos(theta), sin(theta))."""
    return np.array([math.cos(theta), math.sin(theta)], dtype=dtype)


def rotate(
    q: np.ndarray,
    delta: float,
    normalize: bool = False,
) -> np.ndarray:
    """Rotate unit real pair q by angle delta."""
    if not is_unit_pair(q):
        raise ValueError(f"rotate requires unit pair, got {q}")
    rot = unit_pair_from_angle(delta, dtype=q.dtype)
    q_next = mul(q, rot)
    if normalize:
        nrm = float(np.linalg.norm(q_next))
        if nrm == 0.0 or not math.isfinite(nrm):
            raise ValueError("Nonfinite or zero norm during rotate normalization")
        q_next = (q_next / nrm).astype(q.dtype, copy=False)
    if not check_finite(q_next):
        raise ValueError("Nonfinite result in rotate")
    return q_next


def prototype_pairs(period: int, dtype: np.dtype = np.float32) -> np.ndarray:
    """Frozen prototype unit pairs q(j) = (cos(2*pi*j/P), sin(2*pi*j/P)) for j=0..P-1."""
    if period <= 0:
        raise ValueError(f"period must be positive, got {period}")
    angles = (2.0 * math.pi / period) * np.arange(period, dtype=np.float64)
    pairs = np.stack([np.cos(angles), np.sin(angles)], axis=-1).astype(dtype)
    return pairs


def project(q: np.ndarray, period: int) -> int:
    """Frozen prototype projection: argmax_j dot(q, q(j)), lowest ID breaks ties."""
    if not is_unit_pair(q):
        raise ValueError(f"project requires unit pair, got {q}")
    protos = prototype_pairs(period, dtype=q.dtype)
    scores = protos @ q
    if not check_finite(scores):
        raise ValueError("Nonfinite scores in project")
    return int(np.argmax(scores))


def relative(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    """Relative phase unit pair: mul(qa, conj(qb))."""
    if not is_unit_pair(qa) or not is_unit_pair(qb):
        raise ValueError("relative requires unit pairs")
    return mul(qa, conj(qb))


def power(q: np.ndarray, exponent: int) -> np.ndarray:
    """Integer power of a unit pair via binary exponentiation."""
    if not isinstance(exponent, (int, np.integer)):
        raise TypeError(f"power exponent must be integer, got {type(exponent)}")
    if not is_unit_pair(q):
        raise ValueError(f"power requires unit pair, got {q}")
    exp = int(exponent)
    base = conj(q) if exp < 0 else q.copy()
    n = abs(exp)
    res = np.array([1.0, 0.0], dtype=q.dtype)
    while n > 0:
        if n & 1:
            res = mul(res, base)
        base = mul(base, base)
        n >>= 1
    if not check_finite(res):
        raise ValueError("Nonfinite result in power")
    return res


def compare(a: int | bool, b: int | bool) -> bool:
    """Exact equality comparison on same-type IDs or integers."""
    a_is_bool = isinstance(a, (bool, np.bool_))
    b_is_bool = isinstance(b, (bool, np.bool_))
    if a_is_bool != b_is_bool:
        raise TypeError(f"compare requires same type, got {type(a)} and {type(b)}")
    if not a_is_bool and not (
        isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer))
    ):
        raise TypeError(f"compare requires int or bool, got {type(a)} and {type(b)}")
    return bool(a == b)


def select(flag: bool, a: T, b: T) -> T:
    """Select a if flag is True, else b."""
    if not isinstance(flag, (bool, np.bool_)):
        raise TypeError(f"select requires bool flag, got {type(flag)}")
    return a if flag else b
