import torch

from ldgn.memory import Codebook
from ldgn.v5_discovery import (evaluate_greedy, generic_beam_search, train_generic_discovery,
                               tiny_ladder_episode)
from ldgn.orchestrator import InstructionPolicy


def test_uniform_search_discovers_tiny_write_and_query():
    ep = tiny_ladder_episode(0, 123)
    cb = Codebook.create(D=32, seed=42)
    trace = generic_beam_search(None, ep, cb, beam_width=512)
    assert trace is not None and len(trace) > 0


def test_uniform_search_discovers_conditional_write():
    ep = tiny_ladder_episode(4, 456)
    cb = Codebook.create(D=32, seed=42)
    trace = generic_beam_search(None, ep, cb, beam_width=512)
    assert trace is not None and len(trace) > 0


def test_distilled_policy_is_valid_and_evaluates():
    policy = InstructionPolicy(arm="state_conditioned")
    ep = tiny_ladder_episode(1, 789)
    cb = Codebook.create(D=32, seed=42)
    assert greedy_available(policy, ep, cb)


def greedy_available(policy, ep, cb):
    from ldgn.v5_discovery import greedy_episode
    return greedy_episode(policy, ep, cb) in (None, ep.target)


def test_training_runs_and_records_history():
    p, cb, h = train_generic_discovery(__import__('ldgn.v5_discovery', fromlist=['DiscoveryConfig']).DiscoveryConfig(
        seed=54, rounds=1, episodes_per_round=8, beam_width=64, epochs=1, level=2))
    assert h and p.param_count() > 0
    eps = [tiny_ladder_episode(2, 900 + i) for i in range(8)]
    ev = evaluate_greedy(p, eps, cb)
    assert 0.0 <= ev["balanced_accuracy"] <= 1.0
