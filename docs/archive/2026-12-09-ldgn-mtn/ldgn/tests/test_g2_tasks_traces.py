"""Gate G2 tests: independent oracle, task generators, edge cases, and trace replay."""

from ldgn.memory import Codebook
from ldgn.tasks import (
    generate_tcc012_batch,
    generate_tcc4_counterfactual_pairs,
    generate_tcc4_primary,
    oracle_tcc4,
)
from ldgn.traces import replay_oracle_episode
from ldgn.types import EMPTY_VALUE, NUM_VALUES, Token, TokenType


def test_tcc012_oracle_replay_agreement():
    cb_kv = Codebook.create(D=32, seed=42)
    cb_128 = Codebook.create(D=128, seed=42)
    for task in ("TCC-0", "TCC-1", "TCC-2"):
        eps, stats = generate_tcc012_batch(task, length=64, num_episodes=20, seed=10)
        assert stats.accepted == 20
        for ep in eps:
            pred_kv, _, err_kv, _ = replay_oracle_episode(ep, cb_kv, kv_mode=True)
            assert err_kv is None
            assert pred_kv == ep.target

            pred_128, _, err_128, _ = replay_oracle_episode(ep, cb_128, D=128, kv_mode=False)
            assert err_128 is None
            assert pred_128 == ep.target


def test_tcc4_primary_quotas_and_replay():
    cb = Codebook.create(D=32, seed=42)
    eps, stats = generate_tcc4_primary(length=32, num_episodes=32, seed=11)
    assert stats.accepted == 32
    empty_cnt = sum(1 for e in eps if e.target == EMPTY_VALUE)
    assert empty_cnt == 16
    for v in range(NUM_VALUES):
        assert sum(1 for e in eps if e.target == v) == 1

    for ep in eps:
        pred, writes, err, _ = replay_oracle_episode(ep, cb)
        assert err is None
        assert pred == ep.target
        assert writes == ep.audit.all_writes


def test_tcc4_counterfactual_pairs_and_replay():
    cb = Codebook.create(D=32, seed=42)
    pairs = generate_tcc4_counterfactual_pairs(length=32, num_pairs=16, seed=99)
    assert len(pairs) == 16
    for pos, neg in pairs:
        assert pos.target != EMPTY_VALUE
        assert neg.target == EMPTY_VALUE
        p_pred, _, p_err, _ = replay_oracle_episode(pos, cb)
        n_pred, _, n_err, _ = replay_oracle_episode(neg, cb)
        assert p_err is None and n_err is None
        assert p_pred == pos.target
        assert n_pred == neg.target


def test_tcc4_edge_fixtures():
    cb = Codebook.create(D=32, seed=42)
    cfg = Token(token_type=TokenType.CONFIG, trigger_key=0, trigger_value=3, dest_key=1, delay=2)

    # 1. Insufficient events (only 1 event after ARM when k=2) -> EMPTY
    ep1_tokens = (
        cfg,
        Token(token_type=TokenType.WRITE, key=0, value=3),
        Token(token_type=TokenType.ARM),
        Token(token_type=TokenType.EVENT, value=12),
        Token(token_type=TokenType.QUERY, key=1),
    )
    a1 = oracle_tcc4(ep1_tokens)
    assert a1.answer == EMPTY_VALUE

    # 2. Repeated ARM while active does not reset timer
    ep2_tokens = (
        cfg,
        Token(token_type=TokenType.WRITE, key=0, value=3),
        Token(token_type=TokenType.ARM),
        Token(token_type=TokenType.EVENT, value=5),
        Token(token_type=TokenType.ARM),  # active=True, must be ignored!
        Token(token_type=TokenType.EVENT, value=11),  # 2nd event -> writes 11
        Token(token_type=TokenType.QUERY, key=1),
    )
    a2 = oracle_tcc4(ep2_tokens)
    assert a2.answer == 11

    # 3. Missing trigger -> EMPTY
    ep3_tokens = (
        cfg,
        Token(token_type=TokenType.ARM),
        Token(token_type=TokenType.EVENT, value=4),
        Token(token_type=TokenType.EVENT, value=5),
        Token(token_type=TokenType.QUERY, key=1),
    )
    a3 = oracle_tcc4(ep3_tokens)
    assert a3.answer == EMPTY_VALUE
    assert a3.arm_activations == 0

    # Verify replay on all edge fixtures
    from ldgn.tasks import Episode
    for i, (toks, aud) in enumerate([(ep1_tokens, a1), (ep2_tokens, a2), (ep3_tokens, a3)]):
        ep = Episode(episode_id=i, task="TCC-4", length=len(toks), tokens=toks, target=aud.answer, audit=aud)
        pred, writes, err, _ = replay_oracle_episode(ep, cb)
        assert err is None
        assert pred == aud.answer
        assert writes == aud.all_writes
