"""Gate G4 tests: GRU baseline shapes, determinism, and training smoke."""

import numpy as np
import torch

from ldgn.baseline_gru import (
    GRUConfig,
    GRUEpisodeClassifier,
    encode_token_ids,
    evaluate_gru,
    train_gru,
)
from ldgn.tasks import generate_tcc4_primary


def test_gru_token_encoding_and_shapes():
    eps, _ = generate_tcc4_primary(length=16, num_episodes=4, seed=5)
    arr = encode_token_ids(eps[0])
    assert arr.shape == (16, 9)
    assert arr[:, 0].min() >= 0 and arr[:, 0].max() <= 4  # token types
    model = GRUEpisodeClassifier()
    ids = torch.from_numpy(arr).unsqueeze(0).repeat(2, 1, 1)
    logits = model(ids)
    assert logits.shape == (2, 17)


def test_gru_determinism_and_training_smoke():
    cfg = GRUConfig(seed=7, updates=10)
    m1, l1 = train_gru(cfg)
    m2, l2 = train_gru(cfg)
    assert l1 == l2
    assert all(np.isfinite(l1))
    eps, _ = generate_tcc4_primary(length=32, num_episodes=32, seed=8)
    ev = evaluate_gru(m1, eps)
    assert 0.0 <= ev["bal"] <= 1.0
    # Same seed, same eval set -> identical predictions
    ev2 = evaluate_gru(m2, eps)
    assert ev == ev2
