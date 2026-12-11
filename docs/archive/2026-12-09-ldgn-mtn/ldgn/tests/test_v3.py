"""LDGN 3.0 prototype tests: macros, beam search (answer-only), policy shapes."""

import numpy as np
import torch

from ldgn.bench.tcc_convert import build_recall_episodes
from ldgn.memory import Codebook
from ldgn.tasks import generate_tcc012_batch, generate_tcc4_primary
from ldgn.v3 import (MACROS, MacroPolicy, beam_search_episode, evaluate_macro,
                     macro_mask, run_greedy_episode)
from ldgn.types import TokenType

CB = Codebook.create(D=32, seed=42)


def test_macro_masks_by_token_type():
    from ldgn.executor import begin_token, create_context
    from ldgn.types import Token
    w = create_context()
    for tt, names in ((TokenType.CONFIG, {"LOAD_CONFIG", "SKIP"}),
                      (TokenType.WRITE, {"OVERWRITE", "IGNORE"}),
                      (TokenType.ARM, {"NOOP"}),
                      (TokenType.QUERY, {"QUERY_DIRECT", "EMIT_EMPTY"})):
        m = macro_mask(tt, w)
        assert {MACROS[i] for i in np.flatnonzero(m)} == names
    # plain EVENT without timer config: ROTATE only
    begin_token(w, Token(token_type=TokenType.EVENT), 0)
    assert {MACROS[i] for i in np.flatnonzero(macro_mask(TokenType.EVENT, w))} == {"ROTATE", "NOOP"}
    # timer task EVENT switches to TICK_SEQ only after LOAD_CONFIG fills registers
    from ldgn.v3 import run_macro
    begin_token(w, Token(token_type=TokenType.CONFIG, trigger_key=1, trigger_value=2,
                         dest_key=3, delay=2), 1)
    run_macro(w, "LOAD_CONFIG", CB if 'CB' in globals() else __import__('ldgn.memory', fromlist=['Codebook']).Codebook.create(D=32, seed=42))
    begin_token(w, Token(token_type=TokenType.EVENT), 2)
    assert {MACROS[i] for i in np.flatnonzero(macro_mask(TokenType.EVENT, w))} == {"TICK_SEQ", "NOOP"}
    # residue-bearing query exposes QUERY_COND
    begin_token(w, Token(token_type=TokenType.QUERY, key=1, residue=3), 3)
    assert {MACROS[i] for i in np.flatnonzero(macro_mask(TokenType.QUERY, w))} == {"QUERY_COND", "EMIT_EMPTY"}


def test_beam_search_finds_answers_without_oracle():
    # Untrained (uniform) beam search must solve small episodes from final answer alone
    for gen, task in ((lambda: generate_tcc4_primary(length=16, num_episodes=8, seed=3)[0], "TCC-4"),
                      (lambda: generate_tcc012_batch("TCC-2", length=16, num_episodes=8, seed=3)[0], "TCC-2")):
        solved = 0
        for ep in gen():
            if beam_search_episode(None, ep, CB, beam_width=256) is not None:
                solved += 1
        assert solved == 8, (task, solved)


def test_beam_search_delayed_recall():
    eps = build_recall_episodes(8, 8, seed=4, mode="delayed_recall", delay=64)
    solved = sum(beam_search_episode(None, ep, CB, beam_width=8) is not None for ep in eps)
    assert solved == 8


def test_macro_policy_shapes_and_greedy_runs():
    p = MacroPolicy()
    assert p.param_count() > 0
    eps, _ = generate_tcc4_primary(length=16, num_episodes=4, seed=5)
    pred = run_greedy_episode(p, eps[0], CB)  # untrained: just must execute
    assert pred is None or 0 <= pred <= 16
    ev = evaluate_macro(p, list(eps), CB)
    assert 0.0 <= ev["balanced_accuracy"] <= 1.0
