"""Industry synthetic benchmarks, generated in-house so every model sees identical data.

Group word problem (Merrill et al. 2024, "The Illusion of State"; DeltaProduct, Siems et al. 2025):
    input  g_1 ... g_T, group elements as tokens; target at every position i: g_i . g_{i-1} ... g_1 (running product).
    Groups: S3 (6), A5 (60), S5 (120). Published protocol trains at length 128 and tests up to 512 (DeltaProduct).

MQAR (Arora et al. 2023, Zoology, Appendix E.1 Algorithm 1):
    vocab C; keys from the first half, values from the second; D key-value pairs at positions 0..2D-1; each key appears
    again at a later position drawn with power-law weight (alpha = 0.1) over [2D, T); the label at the second
    occurrence is the paired value; every other position is unlabelled (-100). Filler token: 0 (the paper's algorithm
    does not state the filler; 0 is a reserved token here, never a key or value).
"""
from __future__ import annotations

import itertools
import sys
from functools import lru_cache
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lm.corpus import sample_windows as _lm_windows  # noqa: E402

IGNORE = -100


@lru_cache(maxsize=None)
def group(name: str):
    """Elements as permutation tuples and the multiplication table mul[a, b] = a . b (apply b first, then a)."""
    if name == "S3":
        els = list(itertools.permutations(range(3)))
    elif name == "S5":
        els = list(itertools.permutations(range(5)))
    elif name == "A5":
        def even(p):
            inv = sum(1 for i in range(5) for j in range(i + 1, 5) if p[i] > p[j])
            return inv % 2 == 0
        els = [p for p in itertools.permutations(range(5)) if even(p)]
    else:
        raise ValueError(name)
    idx = {p: i for i, p in enumerate(els)}
    n = len(els)
    mul = torch.empty(n, n, dtype=torch.long)
    for i, a in enumerate(els):
        for j, b in enumerate(els):
            mul[i, j] = idx[tuple(a[b[k]] for k in range(len(a)))]
    return els, mul


def lm_text(n: int, T: int, g: torch.Generator, split: str = "train"):
    """Byte-level next-token windows from the LM corpus (vocab 256).

    x (n, T-1) bytes, y (n, T-1) next bytes. Train/test regions are disjoint
    by manifest construction; the guard gap exceeds any window length.
    """
    return _lm_windows(n, T, g, split)


def word_problem(n: int, T: int, g: torch.Generator, name: str = "S5"):
    """x (n, T) group-element tokens, y (n, T) running products y_i = x_i . y_{i-1}."""
    els, mul = group(name)
    x = torch.randint(0, len(els), (n, T), generator=g)
    y = torch.empty_like(x)
    acc = x[:, 0]
    y[:, 0] = acc
    for t in range(1, T):
        acc = mul[x[:, t], acc]
        y[:, t] = acc
    return x, y


def mqar(n: int, T: int, D: int, g: torch.Generator, vocab: int = 8192, alpha: float = 0.1):
    """Zoology Algorithm 1. Returns x (n, T), y (n, T) with IGNORE except at the D query positions."""
    assert 4 * D <= T, "need room for D pairs and D queries"
    half = vocab // 2
    x = torch.zeros(n, T, dtype=torch.long)
    y = torch.full((n, T), IGNORE, dtype=torch.long)
    keys = torch.stack([torch.randperm(half - 1, generator=g)[:D] + 1 for _ in range(n)])   # 0 reserved for filler
    vals = torch.randint(half, vocab, (n, D), generator=g)
    x[:, 0:2 * D:2] = keys
    x[:, 1:2 * D:2] = vals
    pos = torch.arange(2 * D, T, dtype=torch.float)
    w = (pos - 2 * D + 1) ** (-alpha)                       # power law over the gap, alpha = 0.1 (Zoology F.1)
    for i in range(n):
        q = torch.multinomial(w, D, replacement=False, generator=g) + 2 * D
        x[i, q] = keys[i]
        y[i, q] = vals[i]
    return x, y
