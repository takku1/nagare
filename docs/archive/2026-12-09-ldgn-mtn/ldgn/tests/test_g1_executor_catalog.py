"""Gate G1 tests: transactional executor, budget, rollback, catalog, and mask invariance."""

import numpy as np

from ldgn.catalog import CATALOG, CATALOG_SIZE, LABEL_TO_ID, catalog_hash, valid_mask
from ldgn.executor import begin_token, create_context, step
from ldgn.memory import Codebook
from ldgn.types import EMPTY_VALUE, Token, TokenType


def test_catalog_deterministic_and_hashed():
    h1 = catalog_hash(CATALOG)
    h2 = catalog_hash(CATALOG)
    assert h1 == h2
    assert CATALOG_SIZE == len(CATALOG)
    labels = [inst.label for inst in CATALOG]
    assert len(set(labels)) == CATALOG_SIZE


def test_stop_emit_noop_and_temp_reset():
    cb = Codebook.create(D=32, seed=1)
    w = create_context(B=8, D=32)

    cfg = Token(token_type=TokenType.CONFIG, trigger_key=0, trigger_value=5, dest_key=1, delay=2)
    begin_token(w, cfg, 0)
    step(w, LABEL_TO_ID["LOAD_CONFIG(X.config)->R,Q"], cb)
    step(w, LABEL_TO_ID["NOOP"], cb)
    step(w, LABEL_TO_ID["STOP"], cb)
    assert w.terminal
    assert w.failure_reason is None
    assert w.emitted_value is None
    assert w.R.trig_key == 0

    # New token clears T
    q_tok = Token(token_type=TokenType.QUERY, key=1)
    begin_token(w, q_tok, 1)
    assert w.T.val is None and w.T.flag is None and w.T.vec is None
    step(w, LABEL_TO_ID["EMIT(CONST_EMPTY)->OUT"], cb)
    assert w.terminal
    assert w.emitted_value == EMPTY_VALUE
    assert w.failure_reason is None


def test_budget_exhaustion_rolls_back():
    cb = Codebook.create(D=32, seed=2)
    w = create_context(B=4, D=32)
    wr = Token(token_type=TokenType.WRITE, key=0, value=7)
    begin_token(w, wr, 0)
    step(w, LABEL_TO_ID["OVERWRITE(X.key,X.value)->M"], cb)
    assert bool(w.M.occupancy[0, 0]) is True
    # Burn remaining 3 microsteps with NOOP without STOP -> budget exhaustion
    step(w, LABEL_TO_ID["NOOP"], cb)
    step(w, LABEL_TO_ID["NOOP"], cb)
    step(w, LABEL_TO_ID["NOOP"], cb)
    assert w.terminal
    assert w.failure_reason == "budget_exhausted"
    # Rolled back!
    assert bool(w.M.occupancy[0, 0]) is False
    assert len(w.J.writes) == 0


def test_event_once_and_non_event_cannot_tick():
    cb = Codebook.create(D=32, seed=3)
    w = create_context(B=8, D=32)
    cfg = Token(token_type=TokenType.CONFIG, trigger_key=0, trigger_value=1, dest_key=2, delay=2)
    begin_token(w, cfg, 0)
    # TICK invalid on CONFIG
    m = valid_mask(w)
    assert not m[LABEL_TO_ID["TICK(R.timer)->R.timer"]]
    assert not m[LABEL_TO_ID["ROTATE(Q.pair)->Q.pair"]]
    step(w, LABEL_TO_ID["LOAD_CONFIG(X.config)->R,Q"], cb)
    step(w, LABEL_TO_ID["STOP"], cb)

    ev = Token(token_type=TokenType.EVENT, value=9)
    begin_token(w, ev, 1)
    assert valid_mask(w)[LABEL_TO_ID["TICK(R.timer)->R.timer"]]
    step(w, LABEL_TO_ID["TICK(R.timer)->R.timer"], cb)
    assert w.consumed is True
    # Second TICK masked out!
    assert not valid_mask(w)[LABEL_TO_ID["TICK(R.timer)->R.timer"]]
    # Attempting invalid second TICK rolls back
    step(w, LABEL_TO_ID["TICK(R.timer)->R.timer"], cb)
    assert w.terminal
    assert w.failure_reason is not None


def test_mask_invariance_under_value_counterfactuals():
    """Structural mask must not depend on stored values, match predicates, or timer_active."""
    cb = Codebook.create(D=32, seed=4)
    w1 = create_context(B=8, D=32)
    w2 = create_context(B=8, D=32)

    cfg = Token(token_type=TokenType.CONFIG, trigger_key=0, trigger_value=5, dest_key=1, delay=2)
    for w in (w1, w2):
        begin_token(w, cfg, 0)
        step(w, LABEL_TO_ID["LOAD_CONFIG(X.config)->R,Q"], cb)
        step(w, LABEL_TO_ID["STOP"], cb)

    # Write matching value in w1, nonmatching value in w2
    begin_token(w1, Token(token_type=TokenType.WRITE, key=0, value=5), 1)
    step(w1, LABEL_TO_ID["OVERWRITE(X.key,X.value)->M"], cb)
    step(w1, LABEL_TO_ID["STOP"], cb)

    begin_token(w2, Token(token_type=TokenType.WRITE, key=0, value=9), 1)
    step(w2, LABEL_TO_ID["OVERWRITE(X.key,X.value)->M"], cb)
    step(w2, LABEL_TO_ID["STOP"], cb)

    # On ARM, masks at every microstep must be identical
    arm = Token(token_type=TokenType.ARM)
    begin_token(w1, arm, 2)
    begin_token(w2, arm, 2)
    for act_label in [
        "UNBIND(R.trig_key)->T.vec",
        "CLEANUP(T.vec)->T.val",
        "COMPARE(T.val,R.trig_val)->T.flag",
    ]:
        np.testing.assert_array_equal(valid_mask(w1), valid_mask(w2))
        step(w1, LABEL_TO_ID[act_label], cb)
        step(w2, LABEL_TO_ID[act_label], cb)
    np.testing.assert_array_equal(valid_mask(w1), valid_mask(w2))
