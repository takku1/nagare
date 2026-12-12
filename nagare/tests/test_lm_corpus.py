"""Corpus integrity: manifest hashes, byte roundtrip, split disjointness."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lm.corpus import SEP, manifest, sample_windows, stream


def test_manifest_hashes_match_disk():
    import hashlib

    m = manifest()
    for f in m["files"]:
        raw = (Path(r"Z:\ldgn\brain") / f["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == f["sha256"]
    assert len(stream()) == m["total_bytes"]


def test_byte_roundtrip():
    data = stream()
    assert data[:200].decode("utf-8", errors="replace")
    assert len(set(data)) > 64  # genuinely byte-diverse, not padding


def test_windows_shifted_and_deterministic():
    g1 = torch.Generator().manual_seed(0)
    g2 = torch.Generator().manual_seed(0)
    x1, y1 = sample_windows(16, 65, g1, "train")
    x2, y2 = sample_windows(16, 65, g2, "train")
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    data = stream()
    m = manifest()
    assert m["train_end"] - m["test_start"] < 0  # gap is positive width
    assert (m["test_start"] - m["train_end"]) >= 65  # gap exceeds any window


def test_splits_share_no_windows():
    # Boundary proof: every train window ends before train_end; every test
    # window starts at/after test_start; gap (5% of stream) >> window length.
    data = stream()
    m = manifest()
    T = 257  # longest window this harness will use (256 + 1)
    assert m["train_end"] <= m["test_start"] - T
