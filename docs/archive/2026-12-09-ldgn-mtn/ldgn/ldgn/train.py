"""Training loops for LDGN 2.1: trace-supervised (E1a/E1b) and answer-only policy (E1c)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn

from ldgn.catalog import valid_mask
from ldgn.executor import begin_token, create_context, step
from ldgn.memory import Codebook
from ldgn.orchestrator import ArmMode, InstructionPolicy, LinearValueBaseline, extract_features
from ldgn.tasks import Episode, generate_tcc012_batch, generate_tcc4_primary
from ldgn.traces import oracle_action_for_context
from ldgn.types import DEFAULT_B, DEFAULT_D, DEFAULT_S, TOKEN_TYPE_TO_ID


@dataclass
class TrainConfig:
    task: str = "TCC-4"
    arm: ArmMode = "state_conditioned"
    kv_mode: bool = False
    seed: int = 1
    updates: int = 2000
    batch_size: int = 32
    lr: float = 0.003
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    B: int = DEFAULT_B
    S: int = DEFAULT_S
    D: int = DEFAULT_D
    codebook_seed: int = 42
    # Bench extension: custom episode source + oracle action fn. When set, these
    # replace the TCC generators/oracle so bench tasks can reuse LDGN training.
    episode_fn: Optional[Callable[[int, int, int], List[Episode]]] = None
    oracle_fn: Optional[Callable[[Any, str], int]] = None


def _curriculum_length(step_idx: int, total_updates: int, rng: np.random.Generator) -> int:
    """Curriculum: 1..20% L=8/16; 20..50% L=8/16/32; 50..100% L=8/16/32/64."""
    frac = step_idx / max(1, total_updates)
    if frac < 0.20:
        return int(rng.choice([8, 16]))
    if frac < 0.50:
        return int(rng.choice([8, 16, 32]))
    return int(rng.choice([8, 16, 32, 64]))


def _collect_trace_batch(
    episodes: List[Episode],
    codebook: Codebook,
    arm: ArmMode,
    B: int,
    S: int,
    D: int,
    kv_mode: bool,
    oracle_fn: Optional[Callable[[Any, str], int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run teacher-forced oracle states and collect (tt_id, feat, mask, target_action)."""
    tt_list: List[int] = []
    feat_list: List[np.ndarray] = []
    mask_list: List[np.ndarray] = []
    act_list: List[int] = []

    oracle = oracle_fn or oracle_action_for_context
    task_base = "TCC-4" if episodes[0].task.startswith("TCC-4") else episodes[0].task
    for ep in episodes:
        w = create_context(B=B, S=S, D=D, kv_mode=kv_mode)
        for idx, tok in enumerate(ep.tokens):
            begin_token(w, tok, idx)
            while not w.terminal:
                m = valid_mask(w)
                act = oracle(w, task_base)
                tt_list.append(TOKEN_TYPE_TO_ID[w.x.token_type])
                feat_list.append(extract_features(w, arm))
                mask_list.append(m)
                act_list.append(act)
                step(w, act, codebook)

    return (
        torch.tensor(tt_list, dtype=torch.long),
        torch.from_numpy(np.stack(feat_list, axis=0)),
        torch.from_numpy(np.stack(mask_list, axis=0)),
        torch.tensor(act_list, dtype=torch.long),
    )


def train_trace_supervised(cfg: TrainConfig) -> Tuple[InstructionPolicy, Codebook, List[float]]:
    """Train InstructionPolicy via teacher-forced trace cross-entropy (spec procedure: unweighted mean CE)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    codebook = Codebook.create(D=cfg.D, seed=cfg.codebook_seed)
    policy = InstructionPolicy(arm=cfg.arm)
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    losses: List[float] = []
    for upd in range(1, cfg.updates + 1):
        L = _curriculum_length(upd, cfg.updates, rng)
        ep_seed = int(cfg.seed * 1_000_000 + upd)
        if cfg.episode_fn is not None:
            episodes = cfg.episode_fn(L, cfg.batch_size, ep_seed)
        elif cfg.task == "TCC-4":
            episodes, _ = generate_tcc4_primary(
                length=L, num_episodes=cfg.batch_size, seed=ep_seed
            )
        else:
            episodes, _ = generate_tcc012_batch(
                task=cfg.task, length=L, num_episodes=cfg.batch_size, seed=ep_seed
            )

        tt_ids, feats, masks, targets = _collect_trace_batch(
            episodes, codebook, cfg.arm, cfg.B, cfg.S, cfg.D, cfg.kv_mode,
            oracle_fn=cfg.oracle_fn,
        )

        optimizer.zero_grad()
        log_probs = policy(tt_ids, feats, masks)
        loss = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
        optimizer.step()
        losses.append(float(loss.item()))

    return policy, codebook, losses


def train_policy_gradient(
    cfg: TrainConfig,
) -> Tuple[InstructionPolicy, LinearValueBaseline, Codebook, List[float]]:
    """Train InstructionPolicy from fresh init via answer-only REINFORCE + linear critic."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    codebook = Codebook.create(D=cfg.D, seed=cfg.codebook_seed)
    policy = InstructionPolicy(arm=cfg.arm)
    critic = LinearValueBaseline()
    optimizer = torch.optim.AdamW(
        [
            {"params": policy.parameters()},
            {"params": critic.parameters()},
        ],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    rewards_hist: List[float] = []
    for upd in range(1, cfg.updates + 1):
        L = _curriculum_length(upd, cfg.updates, rng)
        ep_seed = int(cfg.seed * 1_000_000 + upd)
        if cfg.episode_fn is not None:
            episodes = cfg.episode_fn(L, cfg.batch_size, ep_seed)
        elif cfg.task == "TCC-4":
            episodes, _ = generate_tcc4_primary(
                length=L, num_episodes=cfg.batch_size, seed=ep_seed
            )
        else:
            episodes, _ = generate_tcc012_batch(
                task=cfg.task, length=L, num_episodes=cfg.batch_size, seed=ep_seed
            )

        total_actor_loss = torch.tensor(0.0)
        total_critic_loss = torch.tensor(0.0)
        total_entropy = torch.tensor(0.0)
        total_decisions = 0
        batch_rewards: List[float] = []

        for ep in episodes:
            w = create_context(B=cfg.B, S=cfg.S, D=cfg.D, kv_mode=cfg.kv_mode)
            ep_log_probs: List[torch.Tensor] = []
            ep_values: List[torch.Tensor] = []
            ep_entropies: List[torch.Tensor] = []
            microsteps = 0
            failed = False

            for idx, tok in enumerate(ep.tokens):
                begin_token(w, tok, idx)
                while not w.terminal:
                    m = valid_mask(w)
                    tt_id = torch.tensor([TOKEN_TYPE_TO_ID[w.x.token_type]], dtype=torch.long)
                    feat = torch.from_numpy(extract_features(w, cfg.arm)).unsqueeze(0)
                    m_t = torch.from_numpy(m).unsqueeze(0)

                    lp = policy(tt_id, feat, m_t)[0]
                    probs = torch.exp(lp)
                    act = int(torch.multinomial(probs, num_samples=1).item())
                    val_pred = critic(feat)[0]

                    valid_lp = lp[m_t[0]]
                    valid_p = probs[m_t[0]]
                    ent = -(valid_p * valid_lp).sum() if valid_lp.numel() > 1 else torch.tensor(0.0)

                    ep_log_probs.append(lp[act])
                    ep_values.append(val_pred)
                    ep_entropies.append(ent)
                    microsteps += 1

                    step(w, act, codebook)
                if w.failure_reason is not None:
                    failed = True
                    break

            correct = (not failed) and (w.emitted_value == ep.target)
            R = (
                (1.0 if correct else 0.0)
                - (0.1 if failed else 0.0)
                - 0.001 * (float(microsteps) / float(ep.length))
            )
            batch_rewards.append(R)

            if ep_log_probs:
                lp_t = torch.stack(ep_log_probs)
                v_t = torch.stack(ep_values)
                ent_t = torch.stack(ep_entropies)
                r_t = torch.full_like(v_t, R)
                adv = (r_t - v_t).detach()
                total_actor_loss = total_actor_loss + (-(adv * lp_t).sum())
                total_critic_loss = total_critic_loss + (0.5 * ((v_t - r_t) ** 2).sum())
                total_entropy = total_entropy + ent_t.sum()
                total_decisions += len(ep_log_probs)

        if total_decisions > 0:
            loss = (
                total_actor_loss / total_decisions
                + total_critic_loss / total_decisions
                - 0.01 * (total_entropy / total_decisions)
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(policy.parameters()) + list(critic.parameters()), cfg.grad_clip
            )
            optimizer.step()

        rewards_hist.append(float(np.mean(batch_rewards)))

    return policy, critic, codebook, rewards_hist
