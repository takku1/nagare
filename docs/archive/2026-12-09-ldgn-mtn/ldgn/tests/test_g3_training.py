"""Gate G3 tests: trace-supervision smoke and curriculum schedule."""

import numpy as np

from ldgn.train import TrainConfig, _curriculum_length, train_trace_supervised
from ldgn.types import DEFAULT_D


def test_curriculum_stages_cover_all_lengths():
    rng = np.random.default_rng(0)
    early = {_curriculum_length(i, 2000, rng) for i in range(1, 400)}
    mid = {_curriculum_length(i, 2000, rng) for i in range(400, 1000)}
    late = {_curriculum_length(i, 2000, rng) for i in range(1000, 2001)}
    assert early <= {8, 16}
    assert 8 in early and 16 in early
    assert mid <= {8, 16, 32} and 32 in mid
    assert late == {8, 16, 32, 64}


def test_trace_training_smoke():
    cfg = TrainConfig(task="TCC-4", arm="state_conditioned", seed=123, updates=5, D=DEFAULT_D)
    _, _, losses = train_trace_supervised(cfg)
    assert len(losses) == 5
    assert all(np.isfinite(losses))
