"""Binding memory, cleanup, occupancy, and private overwrite ledger for LDGN 2.1."""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np

from ldgn.operators import check_finite, conj, mul
from ldgn.types import (
    DEFAULT_D,
    EMPTY_VALUE,
    EPS_FP32,
    MemoryState,
    NUM_KEYS,
    NUM_VALUES,
)


@dataclass(frozen=True)
class Codebook:
    """Seeded random unit-phase codebooks for keys and values."""

    keys: np.ndarray    # [NUM_KEYS, D, 2]
    values: np.ndarray  # [NUM_VALUES, D, 2]
    D: int
    seed: int

    @classmethod
    def create(
        cls,
        D: int = DEFAULT_D,
        num_keys: int = NUM_KEYS,
        num_values: int = NUM_VALUES,
        seed: int = 42,
        dtype: np.dtype = np.float32,
    ) -> Codebook:
        rng = np.random.default_rng(seed)
        k_angles = rng.uniform(-math.pi, math.pi, size=(num_keys, D))
        v_angles = rng.uniform(-math.pi, math.pi, size=(num_values, D))
        keys = np.stack([np.cos(k_angles), np.sin(k_angles)], axis=-1).astype(dtype)
        values = np.stack([np.cos(v_angles), np.sin(v_angles)], axis=-1).astype(dtype)
        return cls(keys=keys, values=values, D=D, seed=seed)


def bind(k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bind key and value vectors: mul(k, v)."""
    if k.shape != v.shape or k.ndim != 2 or k.shape[1] != 2:
        raise ValueError(f"bind expects matching [D, 2] vectors, got {k.shape} and {v.shape}")
    out = mul(k, v)
    if not check_finite(out):
        raise ValueError("Nonfinite result in bind")
    return out


def unbind(mem: MemoryState, codebook: Codebook, key_id: int, slot: int = 0) -> np.ndarray:
    """Unbind key from memory bank (or return sentinel vector in kv_mode)."""
    if not (0 <= key_id < codebook.keys.shape[0]):
        raise ValueError(f"Invalid key_id {key_id}")
    if not (0 <= slot < mem.bank.shape[0]):
        raise ValueError(f"Invalid slot {slot}")
    if mem.kv_mode:
        if key_id in mem.kv_store:
            val_id = mem.kv_store[key_id]
            return codebook.values[val_id].copy()
        return np.zeros((codebook.D, 2), dtype=mem.bank.dtype)
    k = codebook.keys[key_id]
    m_slot = mem.bank[slot]
    out = mul(conj(k), m_slot)
    if not check_finite(out):
        raise ValueError("Nonfinite result in unbind")
    return out


def cleanup(
    vec: np.ndarray,
    codebook: Codebook,
    occupied: bool = True,
    equal_norm: bool = True,
) -> int:
    """Decode retrieved vector to value ID (0..NUM_VALUES-1) or EMPTY_VALUE."""
    if not check_finite(vec):
        raise ValueError("Nonfinite vector passed to cleanup")
    if not occupied:
        return EMPTY_VALUE
    if float(np.max(np.abs(vec))) == 0.0:
        return EMPTY_VALUE
    V = codebook.values
    # scores[j] = sum_d (vec[d,0]*V[j,d,0] + vec[d,1]*V[j,d,1])
    scores = np.einsum("dc,ndc->n", vec, V)
    if not equal_norm:
        u_norm = float(np.linalg.norm(vec))
        v_norms = np.linalg.norm(V.reshape(V.shape[0], -1), axis=1)
        denom = np.maximum(EPS_FP32, u_norm * v_norms)
        scores = scores / denom
    if not check_finite(scores):
        raise ValueError("Nonfinite scores in cleanup")
    return int(np.argmax(scores))


def overwrite(
    mem: MemoryState,
    codebook: Codebook,
    key_id: int,
    val_id: int,
    slot: int = 0,
) -> None:
    """Atomically overwrite key_id with val_id using the private old-value ledger."""
    if not (0 <= key_id < codebook.keys.shape[0]):
        raise ValueError(f"Invalid key_id {key_id}")
    if not (0 <= val_id < codebook.values.shape[0]):
        raise ValueError(f"Invalid val_id {val_id}")
    if not (0 <= slot < mem.bank.shape[0]):
        raise ValueError(f"Invalid slot {slot}")

    if mem.kv_mode:
        mem.kv_store[key_id] = val_id
        mem.occupancy[slot, key_id] = True
        mem.ledger[slot, key_id] = val_id
        return

    k = codebook.keys[key_id]
    v_new = codebook.values[val_id]
    new_bound = bind(k, v_new)

    old_val_id = int(mem.ledger[slot, key_id])
    if old_val_id >= 0:
        v_old = codebook.values[old_val_id]
        old_bound = bind(k, v_old)
        mem.bank[slot] = mem.bank[slot] - old_bound + new_bound
    else:
        mem.bank[slot] = mem.bank[slot] + new_bound

    if not check_finite(mem.bank[slot]):
        raise ValueError("Nonfinite memory bank after overwrite")

    mem.occupancy[slot, key_id] = True
    mem.ledger[slot, key_id] = val_id


def retain(m: np.ndarray, v: np.ndarray, rho: float) -> np.ndarray:
    """Bounded real-vector retention: m' = rho * m + (1 - rho) * v."""
    if not (0.0 <= rho <= 1.0):
        raise ValueError(f"rho must be in [0, 1], got {rho}")
    if m.shape != v.shape:
        raise ValueError(f"retain shape mismatch: {m.shape} vs {v.shape}")
    out = rho * m + (1.0 - rho) * v
    if not check_finite(out):
        raise ValueError("Nonfinite result in retain")
    return out.astype(m.dtype, copy=False)
