"""Transactional microstep executor for LDGN 2.1."""

from __future__ import annotations

import math
from typing import Callable, Optional
import numpy as np

from ldgn.catalog import CATALOG, CATALOG_SIZE, Instruction, is_structurally_valid
from ldgn.memory import Codebook, cleanup, overwrite, unbind
from ldgn.operators import compare, project, rotate, select
from ldgn.types import (
    ClockState,
    DEFAULT_B,
    DEFAULT_D,
    DEFAULT_S,
    EMPTY_VALUE,
    ExecutionContext,
    JournalState,
    MemoryState,
    RegisterState,
    TempState,
    Token,
    TokenType,
)


def create_context(
    B: int = DEFAULT_B,
    S: int = DEFAULT_S,
    D: int = DEFAULT_D,
    kv_mode: bool = False,
    period: int = 8,
) -> ExecutionContext:
    """Create a fresh initial ExecutionContext for an episode."""
    return ExecutionContext(
        x=Token(token_type=TokenType.CONFIG),
        b=0,
        B=B,
        Q=ClockState(period=period),
        M=MemoryState.create(S=S, D=D, kv_mode=kv_mode),
        R=RegisterState(),
        T=TempState(),
        J=JournalState(),
        consumed=False,
        terminal=False,
        emitted_value=None,
        failure_reason=None,
        token_idx=0,
    )


def begin_token(w: ExecutionContext, x: Token, token_idx: int) -> None:
    """Begin processing a new external token with transactional snapshot."""
    w.x = x
    w.token_idx = token_idx
    w.b = 0
    w.T.clear()
    w.consumed = False
    w.terminal = False
    w.emitted_value = None
    w.failure_reason = None
    w.J.snapshot = (w.Q.clone(), w.M.clone(), w.R.clone())
    w._writes_len_before = len(w.J.writes)  # type: ignore[attr-defined]


def commit_token(w: ExecutionContext) -> None:
    """Commit token writes by discarding the snapshot."""
    w.J.snapshot = None


def rollback_token(w: ExecutionContext, reason: str) -> None:
    """Roll back all persistent mutations from the current token."""
    if w.J.snapshot is not None:
        q_snap, m_snap, r_snap = w.J.snapshot
        w.Q = q_snap
        w.M = m_snap
        w.R = r_snap
        w.J.snapshot = None
    writes_before = getattr(w, "_writes_len_before", len(w.J.writes))
    del w.J.writes[writes_before:]
    w.T.clear()
    w.emitted_value = None
    w.terminal = True
    w.failure_reason = reason


def step(w: ExecutionContext, action_id: int, codebook: Codebook) -> None:
    """Execute one microstep atomically against w."""
    if w.terminal:
        rollback_token(w, "step_after_terminal")
        return
    if w.b >= w.B:
        rollback_token(w, "budget_exhausted")
        return
    if not (0 <= action_id < CATALOG_SIZE):
        rollback_token(w, f"invalid_action_id:{action_id}")
        return

    inst: Instruction = CATALOG[action_id]
    if not is_structurally_valid(inst, w):
        rollback_token(w, f"invalid_structural_action:{inst.label}")
        return

    try:
        _execute_instruction(w, inst, codebook)
    except Exception as exc:
        rollback_token(w, f"exec_error:{exc}")
        return

    w.b += 1
    if not w.terminal and w.b >= w.B:
        rollback_token(w, "budget_exhausted")


def _execute_instruction(w: ExecutionContext, inst: Instruction, codebook: Codebook) -> None:
    op = inst.opcode
    if op == "STOP":
        commit_token(w)
        w.terminal = True
        return

    if op == "NOOP":
        return

    if op == "EMIT":
        src = inst.operands[0]
        if src == "CONST_EMPTY":
            val = EMPTY_VALUE
        elif src == "T.val":
            if w.T.val is None:
                raise ValueError("T.val uninitialized")
            val = int(w.T.val)
        else:
            raise ValueError(f"Unknown EMIT source {src}")
        w.emitted_value = val
        commit_token(w)
        w.terminal = True
        return

    if op == "LOAD_CONFIG":
        if w.x.trigger_key is not None:
            w.R.trig_key = w.x.trigger_key
        if w.x.trigger_value is not None:
            w.R.trig_val = w.x.trigger_value
        if w.x.dest_key is not None:
            w.R.dest_key = w.x.dest_key
        if w.x.delay is not None:
            w.R.delay = w.x.delay
        if w.x.period is not None:
            w.R.period = w.x.period
            w.Q.period = w.x.period
            w.Q.pair = np.array([1.0, 0.0], dtype=w.Q.pair.dtype)
            w.Q.advances = 0
        return

    if op == "ROTATE":
        delta = 2.0 * math.pi / float(w.Q.period)
        next_adv = w.Q.advances + 1
        do_norm = (next_adv % 64) == 0
        w.Q.pair = rotate(w.Q.pair, delta, normalize=do_norm)
        w.Q.advances = next_adv
        w.consumed = True
        return

    if op == "PROJECT":
        w.T.residue = project(w.Q.pair, w.Q.period)
        return

    if op == "UNBIND":
        ref = inst.operands[0]
        if ref == "X.key":
            key_id = w.x.key
        elif ref == "R.trig_key":
            key_id = w.R.trig_key
        elif ref == "R.dest_key":
            key_id = w.R.dest_key
        else:
            raise ValueError(f"Unknown UNBIND ref {ref}")
        if key_id is None:
            raise ValueError(f"Uninitialized key ref {ref}")
        w.T.vec = unbind(w.M, codebook, int(key_id), slot=0)
        w.T.unbound_key = int(key_id)
        return

    if op == "CLEANUP":
        if w.T.vec is None or w.T.unbound_key is None:
            raise ValueError("CLEANUP requires T.vec and T.unbound_key")
        occupied = bool(w.M.occupancy[0, w.T.unbound_key])
        w.T.val = cleanup(w.T.vec, codebook, occupied=occupied)
        return

    if op == "COMPARE":
        lhs_ref, rhs_ref = inst.operands
        if lhs_ref == "T.val" and rhs_ref == "R.trig_val":
            if w.T.val is None or w.R.trig_val is None:
                raise ValueError("COMPARE(T.val, R.trig_val) uninitialized")
            w.T.flag = compare(int(w.T.val), int(w.R.trig_val))
        elif lhs_ref == "T.residue" and rhs_ref == "X.residue":
            if w.T.residue is None or w.x.residue is None:
                raise ValueError("COMPARE(T.residue, X.residue) uninitialized")
            w.T.flag = compare(int(w.T.residue), int(w.x.residue))
        elif lhs_ref == "T.residue" and rhs_ref == "CONST_0":
            if w.T.residue is None:
                raise ValueError("COMPARE(T.residue, CONST_0) uninitialized")
            w.T.flag = compare(int(w.T.residue), 0)
        elif lhs_ref == "R.timer_remaining" and rhs_ref == "CONST_0":
            w.T.flag = compare(int(w.R.timer_remaining), 0)
        else:
            raise ValueError(f"Unknown COMPARE operands {lhs_ref}, {rhs_ref}")
        return

    if op == "SELECT":
        if w.T.flag is None or w.T.val is None:
            raise ValueError("SELECT requires T.flag and T.val")
        w.T.val = int(select(bool(w.T.flag), int(w.T.val), EMPTY_VALUE))
        return

    if op == "OVERWRITE":
        k_ref, _ = inst.operands
        if w.x.value is None:
            raise ValueError("OVERWRITE requires x.value")
        key_id = w.x.key if k_ref == "X.key" else w.R.dest_key
        if key_id is None:
            raise ValueError(f"OVERWRITE key {k_ref} uninitialized")
        val_id = int(w.x.value)
        overwrite(w.M, codebook, int(key_id), val_id, slot=0)
        w.J.writes.append((w.token_idx, int(key_id), val_id))
        return

    if op == "SET_TIMER":
        if w.R.delay is None:
            raise ValueError("SET_TIMER requires R.delay")
        if not w.R.timer_active:
            w.R.timer_active = True
            w.R.timer_remaining = int(w.R.delay)
        return

    if op == "TICK":
        w.consumed = True
        if w.R.timer_active and w.R.timer_remaining > 0:
            w.R.timer_remaining -= 1
        return

    if op == "CLEAR_TIMER":
        w.R.timer_active = False
        w.R.timer_remaining = 0
        return

    raise ValueError(f"Unknown opcode {op}")


def run_token(
    w: ExecutionContext,
    x: Token,
    token_idx: int,
    policy_fn: Callable[[ExecutionContext], int],
    codebook: Codebook,
) -> Optional[int]:
    """Run all microsteps for a single token until STOP, EMIT, or failure."""
    begin_token(w, x, token_idx)
    while not w.terminal:
        action_id = policy_fn(w)
        step(w, action_id, codebook)
    return w.emitted_value
