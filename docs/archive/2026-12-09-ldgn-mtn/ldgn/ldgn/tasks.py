"""Task generators and independent integer/KV oracle for LDGN 2.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from ldgn.types import (
    EMPTY_VALUE,
    NUM_KEYS,
    NUM_VALUES,
    Token,
    TokenType,
    VALID_DELAYS,
    VALID_PERIODS,
)


@dataclass
class OracleAudit:
    """Independent oracle execution result and audit trace."""

    answer: int
    dest_writes: List[Tuple[int, int, int]]  # (token_idx, dest_key, value)
    all_writes: List[Tuple[int, int, int]]
    timer_completions: int
    arm_activations: int


@dataclass
class Episode:
    """A single generated episode with its independent oracle ground truth."""

    episode_id: int
    task: str
    length: int
    tokens: Tuple[Token, ...]
    target: int
    audit: OracleAudit
    designated_arm_idx: Optional[int] = None


@dataclass
class GeneratorStats:
    """Proposal, rejection, and acceptance statistics."""

    proposals: int = 0
    accepted: int = 0
    rejected_insufficient_events: int = 0
    rejected_quota_full: int = 0
    rejected_no_query_write: int = 0
    rejected_balance: int = 0
    designated_arm_matches: int = 0
    timer_completions: int = 0


def oracle_tcc012(tokens: Tuple[Token, ...], task: str = "TCC-2") -> OracleAudit:
    """Independent ordinary integer/KV oracle for TCC-0, TCC-1, and TCC-2."""
    memory: Dict[int, int] = {}
    count = 0
    period = 8
    all_writes: List[Tuple[int, int, int]] = []

    for idx, tok in enumerate(tokens):
        if tok.token_type == TokenType.CONFIG:
            if tok.period is not None:
                period = tok.period
        elif tok.token_type == TokenType.WRITE:
            assert tok.key is not None and tok.value is not None
            memory[tok.key] = tok.value
            all_writes.append((idx, tok.key, tok.value))
        elif tok.token_type == TokenType.EVENT:
            count += 1
        elif tok.token_type == TokenType.QUERY:
            assert tok.key is not None
            req_res = 0 if task == "TCC-0" else (tok.residue if tok.residue is not None else 0)
            if (count % period) == req_res:
                ans = memory.get(tok.key, EMPTY_VALUE)
            else:
                ans = EMPTY_VALUE
            return OracleAudit(
                answer=ans,
                dest_writes=[],
                all_writes=all_writes,
                timer_completions=0,
                arm_activations=0,
            )
    raise ValueError("Episode missing QUERY token")


def oracle_tcc4(tokens: Tuple[Token, ...]) -> OracleAudit:
    """Independent ordinary integer/KV oracle for TCC-4."""
    memory: Dict[int, int] = {}
    active = False
    remaining = 0
    h = u = d = k = -1
    dest_writes: List[Tuple[int, int, int]] = []
    all_writes: List[Tuple[int, int, int]] = []
    timer_completions = 0
    arm_activations = 0

    for idx, tok in enumerate(tokens):
        if tok.token_type == TokenType.CONFIG:
            assert (
                tok.trigger_key is not None
                and tok.trigger_value is not None
                and tok.dest_key is not None
                and tok.delay is not None
            )
            h = tok.trigger_key
            u = tok.trigger_value
            d = tok.dest_key
            k = tok.delay
        elif tok.token_type == TokenType.WRITE:
            assert tok.key is not None and tok.value is not None
            memory[tok.key] = tok.value
            all_writes.append((idx, tok.key, tok.value))
        elif tok.token_type == TokenType.ARM:
            if not active and memory.get(h) == u:
                active = True
                remaining = k
                arm_activations += 1
        elif tok.token_type == TokenType.EVENT:
            assert tok.value is not None
            if active:
                remaining -= 1
                if remaining == 0:
                    memory[d] = tok.value
                    active = False
                    dest_writes.append((idx, d, tok.value))
                    all_writes.append((idx, d, tok.value))
                    timer_completions += 1
        elif tok.token_type == TokenType.QUERY:
            ans = memory.get(d, EMPTY_VALUE)
            return OracleAudit(
                answer=ans,
                dest_writes=dest_writes,
                all_writes=all_writes,
                timer_completions=timer_completions,
                arm_activations=arm_activations,
            )
    raise ValueError("Episode missing QUERY token")


def generate_tcc012_batch(
    task: str,
    length: int,
    num_episodes: int,
    seed: int,
    max_proposals: int = 100_000,
) -> Tuple[List[Episode], GeneratorStats]:
    """Generate balanced TCC-0, TCC-1, or TCC-2 episodes."""
    if task not in ("TCC-0", "TCC-1", "TCC-2"):
        raise ValueError(f"Unsupported task {task}")
    if length < 4:
        raise ValueError(f"Length must be >= 4, got {length}")

    rng = np.random.default_rng(seed)
    stats = GeneratorStats()
    episodes: List[Episode] = []
    match_target = num_episodes // 2
    nonmatch_target = num_episodes - match_target
    match_count = 0
    nonmatch_count = 0

    while len(episodes) < num_episodes:
        if stats.proposals >= max_proposals:
            raise RuntimeError(f"{task} generator exceeded {max_proposals} proposals")
        stats.proposals += 1

        period = 8 if task in ("TCC-0", "TCC-1") else int(rng.choice(VALID_PERIODS))
        q_key = int(rng.integers(0, NUM_KEYS))

        tokens: List[Token] = [Token(token_type=TokenType.CONFIG, period=period)]
        count = 0
        wrote_q_key = False
        for _ in range(1, length - 1):
            if rng.random() < 0.5:
                tokens.append(Token(token_type=TokenType.EVENT))
                count += 1
            else:
                k = int(rng.integers(0, NUM_KEYS))
                v = int(rng.integers(0, NUM_VALUES))
                if k == q_key:
                    wrote_q_key = True
                tokens.append(Token(token_type=TokenType.WRITE, key=k, value=v))

        if not wrote_q_key:
            stats.rejected_no_query_write += 1
            continue

        actual_res = count % period
        if task == "TCC-0":
            is_match = actual_res == 0
            if is_match and match_count >= match_target:
                stats.rejected_balance += 1
                continue
            if not is_match and nonmatch_count >= nonmatch_target:
                stats.rejected_balance += 1
                continue
            req_res = 0
        else:
            want_match = match_count < match_target and (
                nonmatch_count >= nonmatch_target or bool(rng.integers(0, 2))
            )
            if want_match:
                req_res = actual_res
                is_match = True
            else:
                choices = [r for r in range(period) if r != actual_res]
                req_res = int(rng.choice(choices))
                is_match = False

        tokens.append(Token(token_type=TokenType.QUERY, key=q_key, residue=req_res))
        tok_tuple = tuple(tokens)
        audit = oracle_tcc012(tok_tuple, task=task)

        if is_match:
            match_count += 1
        else:
            nonmatch_count += 1
        stats.accepted += 1
        episodes.append(
            Episode(
                episode_id=len(episodes),
                task=task,
                length=length,
                tokens=tok_tuple,
                target=audit.answer,
                audit=audit,
            )
        )

    return episodes, stats


def generate_tcc4_primary(
    length: int,
    num_episodes: int,
    seed: int,
    shuffle_seed: Optional[int] = None,
    max_proposals_per_quota: int = 100_000,
) -> Tuple[List[Episode], GeneratorStats]:
    """Frozen TCC-4 primary generator with outcome quotas and event-availability gate."""
    if length < 8:
        raise ValueError(f"TCC-4 length must be >= 8, got {length}")
    if num_episodes < 2:
        raise ValueError("num_episodes must be >= 2")

    rng = np.random.default_rng(seed)
    shuf_rng = np.random.default_rng(seed + 99991 if shuffle_seed is None else shuffle_seed)

    empty_quota = num_episodes // 2
    nonempty_total = num_episodes - empty_quota
    per_val_base = nonempty_total // NUM_VALUES
    per_val_rem = nonempty_total % NUM_VALUES

    quotas: Dict[int, int] = {EMPTY_VALUE: empty_quota}
    for v in range(NUM_VALUES):
        quotas[v] = per_val_base + (1 if v < per_val_rem else 0)
    counts: Dict[int, int] = {k: 0 for k in quotas}

    stats = GeneratorStats()
    accepted_eps: List[Episode] = []
    max_total_proposals = max_proposals_per_quota * (NUM_VALUES + 1)
    other_keys_table = [[k for k in range(NUM_KEYS) if k != d] for d in range(NUM_KEYS)]

    while len(accepted_eps) < num_episodes:
        if stats.proposals >= max_total_proposals:
            raise RuntimeError(
                f"TCC-4 generator exceeded {max_total_proposals} proposals "
                f"(accepted {len(accepted_eps)}/{num_episodes})"
            )
        stats.proposals += 1

        h = int(rng.integers(0, NUM_KEYS))
        d = int(rng.choice(other_keys_table[h]))
        u = int(rng.integers(0, NUM_VALUES))
        k = int(rng.choice(VALID_DELAYS))

        # Position 1: WRITE(h, v), v == u with prob 0.5
        if rng.random() < 0.5:
            v1 = u
        else:
            v1 = int(rng.integers(0, NUM_VALUES - 1))
            if v1 >= u:
                v1 += 1

        designated_arm = int(rng.integers(2, length - 1))
        tokens: List[Token] = [
            Token(
                token_type=TokenType.CONFIG,
                trigger_key=h,
                trigger_value=u,
                dest_key=d,
                delay=k,
            ),
            Token(token_type=TokenType.WRITE, key=h, value=v1),
        ]

        non_dest_keys = other_keys_table[d]
        events_after_arm = 0
        for pos in range(2, length - 1):
            if pos == designated_arm:
                tokens.append(Token(token_type=TokenType.ARM))
                continue
            r = float(rng.random())
            if r < 0.50:
                val = int(rng.integers(0, NUM_VALUES))
                tokens.append(Token(token_type=TokenType.EVENT, value=val))
                if pos > designated_arm:
                    events_after_arm += 1
            elif r < 0.85:
                wk = int(rng.choice(non_dest_keys))
                wv = int(rng.integers(0, NUM_VALUES))
                tokens.append(Token(token_type=TokenType.WRITE, key=wk, value=wv))
            else:
                tokens.append(Token(token_type=TokenType.ARM))

        tokens.append(Token(token_type=TokenType.QUERY, key=d))

        if events_after_arm < k:
            stats.rejected_insufficient_events += 1
            continue

        tok_tuple = tuple(tokens)
        audit = oracle_tcc4(tok_tuple)
        target = audit.answer

        if counts[target] >= quotas[target]:
            stats.rejected_quota_full += 1
            continue

        counts[target] += 1
        stats.accepted += 1
        if v1 == u:
            stats.designated_arm_matches += 1
        stats.timer_completions += audit.timer_completions

        accepted_eps.append(
            Episode(
                episode_id=len(accepted_eps),
                task="TCC-4",
                length=length,
                tokens=tok_tuple,
                target=target,
                audit=audit,
                designated_arm_idx=designated_arm,
            )
        )

    perm = shuf_rng.permutation(len(accepted_eps))
    shuffled = [accepted_eps[int(i)] for i in perm]
    for new_id, ep in enumerate(shuffled):
        ep.episode_id = new_id
    return shuffled, stats


def fuzz_tcc4_post_arm(rng: np.random.Generator, length: int, designated_arm: int,
                       delay: int, other_keys_table, prohibited_keys: tuple[int, ...]) -> list:
    """Random fuzz suffix with optional early STOP gates."""
    suffix = []
    events_after_arm = 0
    allowed_write_keys = [key for key in range(NUM_KEYS) if key not in prohibited_keys]
    for pos in range(2, length - 1):
        if pos == designated_arm:
            suffix.append(Token(token_type=TokenType.ARM)); continue
        if rng.random() < 0.60:
            val = int(rng.integers(0, NUM_VALUES))
            suffix.append(Token(token_type=TokenType.EVENT, value=val))
            if pos > designated_arm: events_after_arm += 1
        else:
            wk = int(rng.choice(allowed_write_keys))
            suffix.append(Token(token_type=TokenType.WRITE, key=wk, value=int(rng.integers(0, NUM_VALUES))))
    if events_after_arm < delay:
        suffix = []
    return suffix


def generate_tcc4_counterfactual_pairs(
    length: int,
    num_pairs: int,
    seed: int,
    max_proposals: int = 100_000,
) -> List[Tuple[Episode, Episode]]:
    """Generate paired counterfactual episodes differing only in initial WRITE(h, v)."""
    if length < 8:
        raise ValueError(f"TCC-4 length must be >= 8, got {length}")

    rng = np.random.default_rng(seed)
    pairs: List[Tuple[Episode, Episode]] = []
    other_keys_table = [[k for k in range(NUM_KEYS) if k != d] for d in range(NUM_KEYS)]
    proposals = 0

    while len(pairs) < num_pairs:
        if proposals >= max_proposals:
            raise RuntimeError(f"Counterfactual generator exceeded {max_proposals} proposals")
        proposals += 1

        h = int(rng.integers(0, NUM_KEYS))
        d = int(rng.choice(other_keys_table[h]))
        u = int(rng.integers(0, NUM_VALUES))
        k = int(rng.choice(VALID_DELAYS))

        v_nonmatch = int(rng.integers(0, NUM_VALUES - 1))
        if v_nonmatch >= u:
            v_nonmatch += 1

        designated_arm = int(rng.integers(2, length - 1))
        cfg = Token(
            token_type=TokenType.CONFIG,
            trigger_key=h,
            trigger_value=u,
            dest_key=d,
            delay=k,
        )

        # Prohibit other ARM or trigger-key writes after position 1
        allowed_write_keys = [key for key in range(NUM_KEYS) if key != d and key != h]
        suffix: List[Token] = []
        events_after_arm = 0
        for pos in range(2, length - 1):
            if pos == designated_arm:
                suffix.append(Token(token_type=TokenType.ARM))
                continue
            if rng.random() < 0.60:
                val = int(rng.integers(0, NUM_VALUES))
                suffix.append(Token(token_type=TokenType.EVENT, value=val))
                if pos > designated_arm:
                    events_after_arm += 1
            else:
                wk = int(rng.choice(allowed_write_keys))
                wv = int(rng.integers(0, NUM_VALUES))
                suffix.append(Token(token_type=TokenType.WRITE, key=wk, value=wv))

        if events_after_arm < k:
            continue

        suffix.append(Token(token_type=TokenType.QUERY, key=d))

        pos_tokens = (cfg, Token(token_type=TokenType.WRITE, key=h, value=u), *suffix)
        neg_tokens = (cfg, Token(token_type=TokenType.WRITE, key=h, value=v_nonmatch), *suffix)

        pos_audit = oracle_tcc4(pos_tokens)
        neg_audit = oracle_tcc4(neg_tokens)

        if pos_audit.answer == EMPTY_VALUE or neg_audit.answer != EMPTY_VALUE:
            continue

        pid = len(pairs)
        ep_pos = Episode(
            episode_id=2 * pid,
            task="TCC-4-CF-POS",
            length=length,
            tokens=pos_tokens,
            target=pos_audit.answer,
            audit=pos_audit,
            designated_arm_idx=designated_arm,
        )
        ep_neg = Episode(
            episode_id=2 * pid + 1,
            task="TCC-4-CF-NEG",
            length=length,
            tokens=neg_tokens,
            target=neg_audit.answer,
            audit=neg_audit,
            designated_arm_idx=designated_arm,
        )
        pairs.append((ep_pos, ep_neg))

    return pairs
