"""LDGN 5.0-A/B discovery prototype over generic primitive instructions.

The search expands executor micro-instructions, never task-authored solution
macros. Training uses only final emitted answers; accepted trajectories are
distilled into the small instruction policy.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ldgn.catalog import CATALOG, valid_mask
from ldgn.executor import begin_token, create_context, step
from ldgn.memory import Codebook
from ldgn.orchestrator import InstructionPolicy, extract_features
from ldgn.tasks import Episode, OracleAudit
from ldgn.types import DEFAULT_D, EMPTY_VALUE, TOKEN_TYPE_TO_ID, Token, TokenType
from ldgn.v3 import state_signature as _macro_signature


def _state_signature(w) -> tuple:
    """Complete future-relevant signature: persistent state plus temporary registers.

    The v3 signature omits M.bank values and T registers; those determine
    whether two transaction branches commit identically.
    """
    t = w.T
    return (_macro_signature(w), w.b, w.consumed, w.terminal,
            t.val, t.flag, t.unbound_key, t.residue,
            None if t.vec is None else np.around(np.asarray(t.vec), 6).tobytes(),
            np.around(np.asarray(w.M.bank), 6).tobytes(), tuple(w.J.writes))


def _effect_signature(w) -> tuple:
    """Future-relevant state excluding search-cost accounting (w.b)."""
    base = _state_signature(w)
    return base[:2] + base[3:]


def _ep(episode_id: int, task: str, tokens: list[Token], target: int,
        all_writes: list[tuple[int, int, int]] | None = None) -> Episode:
    return Episode(episode_id=episode_id, task=task, length=len(tokens),
                   tokens=tuple(tokens), target=target,
                   audit=OracleAudit(answer=target, dest_writes=[], all_writes=all_writes or [],
                                     timer_completions=0, arm_activations=0))


def tiny_ladder_episode(level: int, seed: int) -> Episode:
    """Construct generic tiny probes, not task-specific solution traces."""
    if not 0 <= level <= 4:
        raise ValueError("tiny_ladder_episode supports levels 0..4")
    rng = np.random.default_rng(91000 + seed * 131 + level)
    if level == 0:
        key, value = int(rng.integers(0, 4)), int(rng.integers(0, 16))
        tokens = [Token(TokenType.WRITE, key=key, value=value), Token(TokenType.QUERY, key=key)]
        return _ep(0, "LDGN5-L0", tokens, value)
    if level == 1:
        n = int(rng.integers(2, 5))
        keys = rng.choice(4, size=n, replace=False)
        values = rng.integers(0, 16, size=n)
        qpos = int(rng.integers(0, n))
        tokens = [Token(TokenType.WRITE, key=int(k), value=int(v)) for k, v in zip(keys, values)]
        tokens.append(Token(TokenType.QUERY, key=int(keys[qpos])))
        return _ep(1, "LDGN5-L1", tokens, int(values[qpos]))
    if level == 2:
        key, old, new = int(rng.integers(0, 4)), int(rng.integers(0, 16)), int(rng.integers(0, 16))
        tokens = [Token(TokenType.WRITE, key=key, value=old),
                  Token(TokenType.WRITE, key=key, value=new),
                  Token(TokenType.QUERY, key=key)]
        return _ep(2, "LDGN5-L2", tokens, new)
    if level == 3:
        target_key = int(rng.integers(0, 4))
        target_val = int(rng.integers(0, 16))
        tokens = [Token(TokenType.WRITE, key=target_key, value=target_val)]
        for _ in range(int(rng.integers(3, 9))):
            k = int(rng.integers(0, 4))
            tokens.append(Token(TokenType.WRITE, key=k, value=int(rng.integers(0, 16))))
        # ensure final value for target key is deterministic on re-write
        tokens.append(Token(TokenType.WRITE, key=target_key, value=target_val))
        tokens.append(Token(TokenType.QUERY, key=target_key))
        return _ep(3, "LDGN5-L3", tokens, target_val)
    # level 4: conditional write through a one-event timer
    trig, dest = int(rng.integers(0, 2)), 2
    u, event_val = int(rng.integers(0, 16)), int(rng.integers(0, 16))
    tokens = [Token(TokenType.CONFIG, trigger_key=trig, trigger_value=u,
                    dest_key=dest, delay=1, period=8),
              Token(TokenType.WRITE, key=trig, value=u),
              Token(TokenType.ARM),
              Token(TokenType.EVENT, value=event_val),
              Token(TokenType.QUERY, key=dest)]
    return _ep(4, "LDGN5-L4", tokens, event_val)


@dataclass
class BeamItem:
    score: float
    w: object
    samples: list = field(default_factory=list)


def _initial_beam() -> list[BeamItem]:
    return [BeamItem(0.0, create_context(D=DEFAULT_D))]


def generic_beam_search(policy: Optional[InstructionPolicy], ep: Episode,
                        codebook: Codebook, beam_width: int = 128,
                        prior_weight: float = 1.0) -> Optional[List]:
    """Beam search over complete legal primitive instructions.

    Legal candidates come from the executor mask. Final-answer equality is
    checked only after every supplied token has a transaction context; no
    intermediate-label or oracle information is consulted.
    """
    beam = _initial_beam()
    for idx, tok in enumerate(ep.tokens):
        expanded: Dict[tuple, BeamItem] = {}
        for item in beam:
            base = copy.deepcopy(item.w)
            begin_token(base, tok, idx)
            tt_id = TOKEN_TYPE_TO_ID[tok.token_type]
            starts = []
            while True:
                w0 = copy.deepcopy(base)
                if w0.terminal:
                    starts.append(BeamItem(item.score, w0, item.samples))
                    break
                starts.append(BeamItem(item.score, w0, item.samples))
                # A transaction itself is the depth unit; expand one step below.
                break
            states = [BeamItem(item.score, copy.deepcopy(base), item.samples)]
            while states:
                next_states: Dict[tuple, BeamItem] = {}
                for state in states:
                    if state.w.terminal or state.w.failure_reason is not None:
                        old = next_states.get(_state_signature(state.w))
                        if old is None or state.score > old.score:
                            next_states[_state_signature(state.w)] = state
                        continue
                    w = state.w
                    mask = valid_mask(w)
                    tt = torch.tensor([tt_id])
                    ft = torch.from_numpy(extract_features(w, "state_conditioned")).unsqueeze(0)
                    mt = torch.from_numpy(mask).unsqueeze(0)
                    if policy is not None:
                        with torch.no_grad():
                            lp = policy(tt, ft, mt)[0].cpu().numpy()
                    else:
                        # Uniform search must not penalize the correct trajectory for
                        # being longer than a one-action shortcut. The beam itself
                        # provides diversity; learned policies supply meaningful priors.
                        lp = np.zeros(mask.shape, dtype=np.float32)
                        lp[~mask] = -1e9
                    for act in np.flatnonzero(mask):
                        w2 = copy.deepcopy(w)
                        sample = (tt_id, extract_features(w, "state_conditioned"), mask, int(act))
                        before = w2.b
                        before_effect = _effect_signature(w)
                        step(w2, int(act), codebook)
                        if w2.failure_reason is not None and w2.b == before:
                            continue
                        # A step that changes nothing except remaining budget is
                        # dominated by the identical state reached one step sooner.
                        if not w2.terminal and _effect_signature(w2) == before_effect:
                            continue
                        w3 = copy.deepcopy(w2)
                        if w3.failure_reason is not None:
                            continue
                        sc = state.score + prior_weight * float(lp[int(act)]) - 0.001
                        old = next_states.get(_state_signature(w3))
                        if old is None or sc > old.score:
                            next_states[_state_signature(w3)] = BeamItem(sc, w3, state.samples + [sample])
                states = sorted(next_states.values(), key=lambda x: x.score, reverse=True)[:beam_width]
                if not states or all(s.w.terminal for s in states):
                    break
            for st in states:
                sig = _state_signature(st.w)
                if st.w.terminal and st.w.failure_reason is None:
                    old = expanded.get(sig)
                    if old is None or st.score > old.score:
                        expanded[sig] = st
        if not expanded:
            return None
        beam = sorted(expanded.values(), key=lambda b: b.score, reverse=True)[:beam_width]
    winners = [b for b in beam if b.w.emitted_value == ep.target and b.w.failure_reason is None]
    if not winners:
        return None
    return max(winners, key=lambda b: b.score).samples


def greedy_episode(policy: InstructionPolicy, ep: Episode, codebook: Codebook) -> Optional[int]:
    w = create_context(D=DEFAULT_D)
    for idx, tok in enumerate(ep.tokens):
        begin_token(w, tok, idx)
        while not w.terminal:
            a = policy.select_action(w, valid_mask(w), deterministic=True)
            step(w, a, codebook)
        if w.failure_reason is not None:
            return None
    return w.emitted_value


def evaluate_greedy(policy: InstructionPolicy, episodes: Sequence[Episode], codebook: Codebook) -> Dict[str, float]:
    empty_tot = empty_ok = non_tot = non_ok = 0
    for ep in episodes:
        ok = greedy_episode(policy, ep, codebook) == ep.target
        if ep.target == EMPTY_VALUE:
            empty_tot += 1; empty_ok += int(ok)
        else:
            non_tot += 1; non_ok += int(ok)
    bal = 0.5 * ((empty_ok / max(1, empty_tot)) + (non_ok / max(1, non_tot))) \
        if (empty_tot and non_tot) else (empty_ok + non_ok) / max(1, empty_tot + non_tot)
    return {"balanced_accuracy": float(bal), "num_episodes": float(len(episodes))}


@dataclass
class DiscoveryConfig:
    seed: int = 1
    rounds: int = 6
    episodes_per_round: int = 48
    beam_width: int = 128
    epochs: int = 3
    lr: float = 3e-3
    hidden_upgrade: int = 0  # retained for interface parity; policy is compact
    level: int = 4


def train_generic_discovery(cfg: DiscoveryConfig):
    """Self-distil successful answer-discovered trajectories into a compact policy."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    codebook = Codebook.create(D=DEFAULT_D, seed=42)
    policy = InstructionPolicy(arm="state_conditioned")
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=0.01)
    dataset: List[Tuple[int, np.ndarray, np.ndarray, int]] = []
    history: list[Dict[str, float]] = []
    for rnd in range(cfg.rounds):
        level = min(cfg.level, rnd)
        eps = [tiny_ladder_episode(level, int(rng.integers(0, 10 ** 6))) for _ in range(cfg.episodes_per_round)]
        found = 0
        for ep in eps:
            s = generic_beam_search(policy if rnd > 0 else None, ep, codebook, cfg.beam_width)
            if s is not None:
                found += 1; dataset.extend(s)
        losses = []
        if dataset:
            tt = torch.tensor([d[0] for d in dataset], dtype=torch.long)
            ft = torch.from_numpy(np.stack([d[1] for d in dataset]))
            mk = torch.from_numpy(np.stack([d[2] for d in dataset]))
            ac = torch.tensor([d[3] for d in dataset], dtype=torch.long)
            for _ in range(cfg.epochs):
                perm = torch.randperm(len(dataset))
                for s0 in range(0, len(dataset), 512):
                    b = perm[s0:s0 + 512]
                    opt.zero_grad()
                    lp = policy(tt[b], ft[b], mk[b])
                    loss = -lp.gather(1, ac[b].unsqueeze(1)).squeeze(1).mean()
                    loss.backward(); torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
                    losses.append(float(loss.item()))
        eval_eps = [tiny_ladder_episode(level, 91000 + i) for i in range(64)]
        ev = evaluate_greedy(policy, eval_eps, codebook)
        history.append({"round": float(rnd), "level": float(level),
                        "search_success": found / max(1, len(eps)),
                        "dataset": float(len(dataset)),
                        "loss": float(np.mean(losses)) if losses else float("nan"),
                        "eval_balanced": ev["balanced_accuracy"]})
    return policy, codebook, history
