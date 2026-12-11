"""Oracle reference traces for teacher-forced diagnostics and replay verification."""

from __future__ import annotations

from typing import List, Optional, Tuple

from ldgn.catalog import LABEL_TO_ID
from ldgn.executor import begin_token, create_context, step
from ldgn.memory import Codebook
from ldgn.tasks import Episode
from ldgn.types import DEFAULT_B, DEFAULT_D, DEFAULT_S, ExecutionContext, TokenType


def _id(label: str) -> int:
    return LABEL_TO_ID[label]


ID_STOP = _id("STOP")
ID_NOOP = _id("NOOP")
ID_LOAD_CONFIG = _id("LOAD_CONFIG(X.config)->R,Q")
ID_OVERWRITE_X = _id("OVERWRITE(X.key,X.value)->M")
ID_OVERWRITE_DEST = _id("OVERWRITE(R.dest_key,X.value)->M")
ID_ROTATE = _id("ROTATE(Q.pair)->Q.pair")
ID_PROJECT = _id("PROJECT(Q.pair)->T.residue")
ID_UNBIND_X = _id("UNBIND(X.key)->T.vec")
ID_UNBIND_TRIG = _id("UNBIND(R.trig_key)->T.vec")
ID_UNBIND_DEST = _id("UNBIND(R.dest_key)->T.vec")
ID_CLEANUP = _id("CLEANUP(T.vec)->T.val")
ID_CMP_TRIG = _id("COMPARE(T.val,R.trig_val)->T.flag")
ID_CMP_RES_X = _id("COMPARE(T.residue,X.residue)->T.flag")
ID_CMP_RES_0 = _id("COMPARE(T.residue,CONST_0)->T.flag")
ID_CMP_TIMER_0 = _id("COMPARE(R.timer_remaining,CONST_0)->T.flag")
ID_SELECT = _id("SELECT(T.flag,T.val,CONST_EMPTY)->T.val")
ID_SET_TIMER = _id("SET_TIMER(R.delay)->R.timer")
ID_TICK = _id("TICK(R.timer)->R.timer")
ID_CLEAR_TIMER = _id("CLEAR_TIMER")
ID_EMIT_VAL = _id("EMIT(T.val)->OUT")


def oracle_action_for_context(w: ExecutionContext, task: str) -> int:
    """Return the deterministic oracle instruction ID for the current context w."""
    tt = w.x.token_type
    b = w.b

    if tt == TokenType.CONFIG:
        return ID_LOAD_CONFIG if b == 0 else ID_STOP

    if tt == TokenType.WRITE:
        return ID_OVERWRITE_X if b == 0 else ID_STOP

    if tt == TokenType.EVENT:
        if task in ("TCC-0", "TCC-1", "TCC-2"):
            return ID_ROTATE if b == 0 else ID_STOP
        # TCC-4
        if b == 0:
            return ID_TICK
        if b == 1:
            return ID_CMP_TIMER_0
        if b == 2:
            if w.R.timer_active and w.T.flag:
                return ID_OVERWRITE_DEST
            return ID_NOOP
        if b == 3:
            if w.R.timer_active and w.T.flag:
                return ID_CLEAR_TIMER
            return ID_NOOP
        return ID_STOP

    if tt == TokenType.ARM:
        if b == 0:
            return ID_UNBIND_TRIG
        if b == 1:
            return ID_CLEANUP
        if b == 2:
            return ID_CMP_TRIG
        if b == 3:
            if (not w.R.timer_active) and w.T.flag:
                return ID_SET_TIMER
            return ID_NOOP
        return ID_STOP

    if tt == TokenType.QUERY:
        if task in ("TCC-0", "TCC-1", "TCC-2"):
            if b == 0:
                return ID_PROJECT
            if b == 1:
                return ID_CMP_RES_0 if task == "TCC-0" else ID_CMP_RES_X
            if b == 2:
                return ID_UNBIND_X
            if b == 3:
                return ID_CLEANUP
            if b == 4:
                return ID_SELECT
            return ID_EMIT_VAL
        # TCC-4
        if b == 0:
            return ID_UNBIND_X
        if b == 1:
            return ID_CLEANUP
        return ID_EMIT_VAL

    raise ValueError(f"Unsupported token type {tt}")


def replay_oracle_episode(
    ep: Episode,
    codebook: Codebook,
    B: int = DEFAULT_B,
    S: int = DEFAULT_S,
    D: int = DEFAULT_D,
    kv_mode: bool = False,
) -> Tuple[Optional[int], List[Tuple[int, int, int]], Optional[str], List[int]]:
    """Execute an episode using the oracle trace policy and return outcome & trace."""
    task_base = "TCC-4" if ep.task.startswith("TCC-4") else ep.task
    w = create_context(B=B, S=S, D=D, kv_mode=kv_mode)
    trace: List[int] = []

    for idx, tok in enumerate(ep.tokens):
        begin_token(w, tok, idx)
        while not w.terminal:
            act = oracle_action_for_context(w, task_base)
            trace.append(act)
            step(w, act, codebook)
        if w.failure_reason is not None:
            return None, w.J.writes, w.failure_reason, trace

    return w.emitted_value, w.J.writes, None, trace
