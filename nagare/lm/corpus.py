"""Minimal byte-level language-model corpus for Nagare competitive evaluation.

Design choices (reproducibility first): raw UTF-8 bytes as tokens (vocab 256,
no external tokenizer or downloads); whole-stream split with a guard gap so no
train window shares bytes with a test window; every source hashed into a
manifest. English-only seed set (~1 MB); multilingual expansion is explicit
future work, not silent scope creep.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRAIN = Path(r"Z:\ldgn\brain")

SOURCES = [
    "psycholinguistics/raw/sapir-1921-language.txt",
    "cognitive-psychology/raw/ebbinghaus-1913-memory.txt",
    "embodied/raw/psychrev-1896-3-4-dewey-reflex-arc.txt",
]

TRAIN_FRAC, GAP_FRAC = 0.80, 0.05  # train [0,.80), gap, test [.85,1.0]
SEP = b"\n\n### DOCUMENT BOUNDARY ###\n\n"


@lru_cache(maxsize=1)
def stream() -> bytes:
    parts = []
    for rel in SOURCES:
        parts.append((BRAIN / rel).read_bytes())
    return SEP.join(parts)


@lru_cache(maxsize=1)
def manifest() -> dict:
    files = []
    for rel in SOURCES:
        raw = (BRAIN / rel).read_bytes()
        files.append({"path": rel, "bytes": len(raw),
                      "sha256": hashlib.sha256(raw).hexdigest()})
    total = len(stream())
    return {"files": files, "total_bytes": total,
            "train_end": int(total * TRAIN_FRAC),
            "test_start": int(total * (TRAIN_FRAC + GAP_FRAC)),
            "split": {"train_frac": TRAIN_FRAC, "gap_frac": GAP_FRAC},
            "vocab": 256, "encoding": "raw-utf8-bytes"}


def sample_windows(n: int, length: int, generator, split: str):
    """Random (T+1)-byte windows; x = first T bytes, y = next-byte shifted.

    Train windows end inside the train region; test windows start inside the
    test region. The guard gap (5% of ~1 MB >> any window) makes shared train/
    test windows impossible by construction.
    """
    import torch

    data = stream()
    m = manifest()
    if split == "train":
        lo, hi = 0, m["train_end"] - length
    elif split == "test":
        lo, hi = m["test_start"], len(data) - length
    else:
        raise ValueError(split)
    assert hi - lo > 0, "region smaller than one window"
    starts = torch.randint(lo, hi, (n,), generator=generator).tolist()
    buf = bytearray(n * length)
    for i, s in enumerate(starts):
        buf[i * length:(i + 1) * length] = data[s:s + length]
    x = torch.tensor(buf, dtype=torch.long).reshape(n, length)
    return x[:, :-1].contiguous(), x[:, 1:].contiguous()
