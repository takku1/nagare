"""LDGN-Bench v1.0 P0 sequence tasks: frozen generators + exact references.

Common interface: generate(task_id, length, num_examples, seed, **params)
-> (inputs [N, L] int64, targets [N] int64). Length includes any query token.
All randomness from explicit seeds; train/dev/confirm splits use disjoint seeds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np

from ldgn.bench.registry import REGISTRY


@dataclass(frozen=True)
class Split:
    inputs: np.ndarray  # [N, L]
    targets: np.ndarray  # [N]


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def gen_parity(length: int, n: int, seed: int) -> Split:
    rng = _rng(seed)
    x = rng.integers(0, 2, size=(n, length)).astype(np.int64)
    return Split(x, (x.sum(axis=1) % 2).astype(np.int64))


def gen_modular(length: int, n: int, seed: int, period: int) -> Split:
    rng = _rng(seed)
    ev = rng.integers(0, 2, size=(n, length - 1)).astype(np.int64)
    x = np.zeros((n, length), dtype=np.int64)
    x[:, :-1] = ev
    x[:, -1] = 2  # query token id (period is task-fixed)
    return Split(x, (ev.sum(axis=1) % period).astype(np.int64))


def gen_binary_add(nbits: int, n: int, seed: int) -> Split:
    rng = _rng(seed)
    a = rng.integers(0, 2 ** nbits, size=n)
    b = rng.integers(0, 2 ** nbits, size=n)
    x = np.zeros((n, 2 * nbits), dtype=np.int64)
    for i in range(nbits):
        x[:, i] = (a >> (nbits - 1 - i)) & 1
        x[:, nbits + i] = (b >> (nbits - 1 - i)) & 1
    return Split(x, (a + b).astype(np.int64))


def gen_selective_copy(length: int, n: int, seed: int, n_marks: int = 4) -> Split:
    """Values 0..15 at marked positions, distractors 16..31, final query = marker ordinal (32+j)."""
    rng = _rng(seed)
    x = rng.integers(16, 32, size=(n, length)).astype(np.int64)
    vals = rng.integers(0, 16, size=(n, n_marks))
    pos = np.stack([rng.choice(length - 1, size=n_marks, replace=False) for _ in range(n)])
    for i in range(n):
        x[i, pos[i]] = vals[i]
    q = rng.integers(0, n_marks, size=n)
    x[:, -1] = 32 + q
    return Split(x, vals[np.arange(n), q].astype(np.int64))


def gen_mqar(n_pairs: int, n: int, seed: int, n_keys: int = 8) -> Split:
    """K (key,value) pairs then one query. Token ids: pair=(key<<4)|value (0..127), query=128+key."""
    rng = _rng(seed)
    L = n_pairs + 1
    x = np.zeros((n, L), dtype=np.int64)
    for i in range(n):
        keys = rng.integers(0, n_keys, size=n_pairs)
        vals = rng.integers(0, 16, size=n_pairs)
        x[i, :n_pairs] = (keys << 4) | vals
        qk = int(keys[rng.integers(0, n_pairs)])
        x[i, n_pairs] = 128 + qk
    return Split(x, exact_mqar(x))


def exact_mqar(x: np.ndarray) -> np.ndarray:
    out = np.zeros(x.shape[0], dtype=np.int64)
    for i in range(x.shape[0]):
        mem = {}
        for t in range(x.shape[1] - 1):
            mem[int(x[i, t]) >> 4] = int(x[i, t]) & 15
        out[i] = mem[int(x[i, -1]) - 128]
    return out


def gen_repeated_key(n_pairs: int, n: int, seed: int, n_keys: int = 4) -> Split:
    """AR with key repetition; target = latest value for the queried key."""
    rng = _rng(seed)
    x = np.zeros((n, n_pairs + 1), dtype=np.int64)
    for i in range(n):
        keys = rng.integers(0, n_keys, size=n_pairs)
        vals = rng.integers(0, 16, size=n_pairs)
        qk = int(rng.integers(0, n_keys))
        if not np.any(keys == qk):
            p = int(rng.integers(0, n_pairs)); keys[p] = qk
        x[i, :n_pairs] = (keys << 4) | vals
        x[i, n_pairs] = 128 + qk
    return Split(x, exact_repeated_key(x))


def exact_repeated_key(x: np.ndarray) -> np.ndarray:
    out = np.zeros(x.shape[0], dtype=np.int64)
    for i in range(x.shape[0]):
        last = -1
        for t in range(x.shape[1] - 1):
            if (int(x[i, t]) >> 4) == int(x[i, -1]) - 128:
                last = int(x[i, t]) & 15
        out[i] = last
    return out


def gen_delayed_recall(delay: int, n: int, seed: int) -> Split:
    """Value at pos 0, `delay` distractors, query token 19. Vocab 0..19."""
    rng = _rng(seed)
    L = delay + 2
    x = rng.integers(1, 16, size=(n, L)).astype(np.int64)
    x[:, -1] = 19
    return Split(x, x[:, 0].copy())


def gen_dyck1(length: int, n: int, seed: int) -> Split:
    """Balanced-parentheses recognition, half valid (random walk bridges), half invalid."""
    rng = _rng(seed)
    assert length % 2 == 0
    x = np.zeros((n, length), dtype=np.int64)
    y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if i % 2 == 0:
            # valid: random Dyck word via stack-biased walk
            bal, seq = 0, []
            for _ in range(length):
                if bal == 0:
                    seq.append(0); bal += 1
                elif bal >= length - len(seq):
                    seq.append(1); bal -= 1
                else:
                    b = int(rng.integers(0, 2)); seq.append(b); bal += 1 if b == 0 else -1
            x[i] = np.asarray(seq); y[i] = 1
        else:
            seq = rng.integers(0, 2, size=length)
            # force invalid with prob ~1 (reject accidentally-valid)
            bal = 0; ok = True
            for b in seq:
                bal += 1 if b == 0 else -1
                if bal < 0: ok = False; break
            if ok and bal == 0:
                seq[0] = 1  # break validity deterministically
            x[i] = seq; y[i] = 0
    return Split(x, y)


GENERATORS = {
    "parity": lambda L, n, s, **p: gen_parity(L, n, s),
    "modular_8": lambda L, n, s, **p: gen_modular(L, n, s, 8),
    "modular_13": lambda L, n, s, **p: gen_modular(L, n, s, 13),
    "modular_19": lambda L, n, s, **p: gen_modular(L, n, s, 19),
    "binary_add": lambda L, n, s, **p: gen_binary_add(p.get("nbits", 8), n, s),
    "selective_copy": lambda L, n, s, **p: gen_selective_copy(L, n, s, p.get("n_marks", 4)),
    "mqar": lambda L, n, s, **p: gen_mqar(p.get("n_pairs", 8), n, s, p.get("n_keys", 8)),
    "repeated_key": lambda L, n, s, **p: gen_repeated_key(p.get("n_pairs", 16), n, s),
    "delayed_recall": lambda L, n, s, **p: gen_delayed_recall(p.get("delay", 64), n, s),
    "dyck1": lambda L, n, s, **p: gen_dyck1(L, n, s),
}


def generate(task_id: str, length: int, num_examples: int, seed: int, **params) -> Split:
    if task_id not in GENERATORS:
        raise ValueError(f"Unknown P0 task {task_id}")
    return GENERATORS[task_id](length, num_examples, seed, **params)


def exact_reference(task_id: str, inputs: np.ndarray, **params) -> np.ndarray:
    """Exact task ceiling computed from inputs (no learning)."""
    if task_id == "parity":
        return (inputs.sum(axis=1) % 2).astype(np.int64)
    if task_id.startswith("modular_"):
        p = int(task_id.split("_")[1])
        return (inputs[:, :-1].sum(axis=1) % p).astype(np.int64)
    if task_id == "binary_add":
        nb = params.get("nbits", 8)
        a = b = 0
        for i in range(nb):
            a = (a << 1) | inputs[:, i]
            b = (b << 1) | inputs[:, nb + i]
        return (a + b).astype(np.int64)
    if task_id == "selective_copy":
        raise ValueError("selective_copy reference needs mark positions; use generator targets")
    if task_id == "mqar":
        return exact_mqar(inputs)
    if task_id == "repeated_key":
        return exact_repeated_key(inputs)
    if task_id == "delayed_recall":
        return inputs[:, 0].copy()
    if task_id == "dyck1":
        out = np.zeros(inputs.shape[0], dtype=np.int64)
        for i in range(inputs.shape[0]):
            bal, ok = 0, True
            for bit in inputs[i]:
                bal += 1 if bit == 0 else -1
                if bal < 0:
                    ok = False; break
            out[i] = int(ok and bal == 0)
        return out
    raise ValueError(task_id)
