"""Evaluation, write-precision/recall, counterfactuals, and shortcut audits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from ldgn.catalog import valid_mask
from ldgn.executor import begin_token, create_context, step
from ldgn.memory import Codebook
from ldgn.orchestrator import InstructionPolicy
from ldgn.tasks import Episode
from ldgn.types import DEFAULT_B, DEFAULT_D, DEFAULT_S, EMPTY_VALUE, TokenType


@dataclass
class EvalMetrics:
    balanced_accuracy: float
    ordinary_accuracy: float
    empty_recall: float
    nonempty_accuracy: float
    write_precision: Optional[float]
    write_recall: Optional[float]
    false_writes: int
    missed_writes: int
    payload_errors: int
    budget_failures: int
    mean_microsteps: float
    num_episodes: int


def evaluate_policy(
    policy: InstructionPolicy,
    episodes: List[Episode],
    codebook: Codebook,
    B: int = DEFAULT_B,
    S: int = DEFAULT_S,
    D: int = DEFAULT_D,
    kv_mode: bool = False,
) -> EvalMetrics:
    """Evaluate a trained InstructionPolicy deterministically on episodes."""
    empty_total = 0
    empty_correct = 0
    nonempty_total = 0
    nonempty_correct = 0
    total_correct = 0

    tp_writes = 0
    pred_writes_total = 0
    oracle_writes_total = 0
    false_writes = 0
    missed_writes = 0
    payload_errors = 0
    budget_failures = 0
    total_microsteps = 0

    for ep in episodes:
        w = create_context(B=B, S=S, D=D, kv_mode=kv_mode)
        failed = False
        for idx, tok in enumerate(ep.tokens):
            begin_token(w, tok, idx)
            while not w.terminal:
                m = valid_mask(w)
                act = policy.select_action(w, m, deterministic=True)
                step(w, act, codebook)
                total_microsteps += 1
            if w.failure_reason is not None:
                failed = True
                if w.failure_reason == "budget_exhausted":
                    budget_failures += 1
                break

        pred = None if failed else w.emitted_value
        is_correct = (not failed) and (pred == ep.target)
        if is_correct:
            total_correct += 1

        if ep.target == EMPTY_VALUE:
            empty_total += 1
            if is_correct:
                empty_correct += 1
        else:
            nonempty_total += 1
            if is_correct:
                nonempty_correct += 1

        # Audit destination writes
        if ep.task.startswith("TCC-4"):
            dest_key = ep.tokens[0].dest_key
            pred_dw = [wr for wr in w.J.writes if wr[1] == dest_key]
            ora_dw = ep.audit.dest_writes
            pred_set = set(pred_dw)
            ora_set = set(ora_dw)
            tp_writes += len(pred_set & ora_set)
            pred_writes_total += len(pred_dw)
            oracle_writes_total += len(ora_dw)

            ora_by_idx = {(t, k): v for (t, k, v) in ora_dw}
            pred_by_idx = {(t, k): v for (t, k, v) in pred_dw}
            for tk, pv in pred_by_idx.items():
                if tk not in ora_by_idx:
                    false_writes += 1
                elif ora_by_idx[tk] != pv:
                    payload_errors += 1
            for tk in ora_by_idx:
                if tk not in pred_by_idx:
                    missed_writes += 1

    empty_rec = empty_correct / empty_total if empty_total > 0 else 0.0
    nonempty_acc = nonempty_correct / nonempty_total if nonempty_total > 0 else 0.0
    bal_acc = 0.5 * (empty_rec + nonempty_acc)
    ord_acc = total_correct / len(episodes) if episodes else 0.0
    w_prec = tp_writes / pred_writes_total if pred_writes_total > 0 else None
    w_rec = tp_writes / oracle_writes_total if oracle_writes_total > 0 else None

    return EvalMetrics(
        balanced_accuracy=bal_acc,
        ordinary_accuracy=ord_acc,
        empty_recall=empty_rec,
        nonempty_accuracy=nonempty_acc,
        write_precision=w_prec,
        write_recall=w_rec,
        false_writes=false_writes,
        missed_writes=missed_writes,
        payload_errors=payload_errors,
        budget_failures=budget_failures,
        mean_microsteps=total_microsteps / max(1, len(episodes)),
        num_episodes=len(episodes),
    )


def evaluate_counterfactual_pairs(
    policy: InstructionPolicy,
    pairs: List[Tuple[Episode, Episode]],
    codebook: Codebook,
    B: int = DEFAULT_B,
    S: int = DEFAULT_S,
    D: int = DEFAULT_D,
    kv_mode: bool = False,
) -> float:
    """Return fraction of counterfactual pairs where BOTH positive and negative are exact."""
    both_correct = 0
    for pos, neg in pairs:
        m_pos = evaluate_policy(policy, [pos], codebook, B=B, S=S, D=D, kv_mode=kv_mode)
        m_neg = evaluate_policy(policy, [neg], codebook, B=B, S=S, D=D, kv_mode=kv_mode)
        if m_pos.ordinary_accuracy == 1.0 and m_neg.ordinary_accuracy == 1.0:
            both_correct += 1
    return both_correct / max(1, len(pairs))


def evaluate_fixed_shortcuts(episodes: List[Episode]) -> Dict[str, float]:
    """Evaluate fixed shortcut baselines (balanced accuracy) on episodes."""
    def bal_acc(preds: List[int]) -> float:
        e_tot = sum(1 for ep in episodes if ep.target == EMPTY_VALUE)
        e_ok = sum(1 for ep, p in zip(episodes, preds) if ep.target == EMPTY_VALUE and p == EMPTY_VALUE)
        n_tot = sum(1 for ep in episodes if ep.target != EMPTY_VALUE)
        n_ok = sum(1 for ep, p in zip(episodes, preds) if ep.target != EMPTY_VALUE and p == ep.target)
        return 0.5 * ((e_ok / max(1, e_tot)) + (n_ok / max(1, n_tot)))

    # 1. Constant EMPTY
    const_empty = [EMPTY_VALUE] * len(episodes)

    # 2. Last EVENT payload
    last_event: List[int] = []
    for ep in episodes:
        val = EMPTY_VALUE
        for tok in ep.tokens:
            if tok.token_type == TokenType.EVENT and tok.value is not None:
                val = tok.value
        last_event.append(val)

    # 3. Unconditional k-th EVENT after designated ARM
    uncond_kth: List[int] = []
    for ep in episodes:
        k = ep.tokens[0].delay or 1
        arm_idx = ep.designated_arm_idx if ep.designated_arm_idx is not None else 2
        ev_seen = 0
        val = EMPTY_VALUE
        for idx in range(arm_idx + 1, len(ep.tokens)):
            tok = ep.tokens[idx]
            if tok.token_type == TokenType.EVENT and tok.value is not None:
                ev_seen += 1
                if ev_seen == k:
                    val = tok.value
                    break
        uncond_kth.append(val)

    return {
        "constant_empty": bal_acc(const_empty),
        "last_event_payload": bal_acc(last_event),
        "unconditional_kth_event": bal_acc(uncond_kth),
    }
