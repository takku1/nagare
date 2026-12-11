"""Feature extraction and learned instruction selection policy for LDGN 2.1."""

from __future__ import annotations

import hashlib
import json
from typing import Literal
import numpy as np
import torch
import torch.nn as nn

from ldgn.catalog import CATALOG_SIZE
from ldgn.types import (
    DEFAULT_B,
    EMPTY_VALUE,
    ExecutionContext,
    NUM_KEYS,
    NUM_VALUES,
    TOKEN_TYPE_LIST,
    TOKEN_TYPE_TO_ID,
)

ArmMode = Literal["state_conditioned", "token_only", "token_mask_audit", "mask_only"]

MAX_PERIOD = 19
FEATURE_SCHEMA = [
    ("microstep_onehot", DEFAULT_B),
    ("consumed", 1),
    ("reg_init_bits", 5),
    ("timer_active", 1),
    ("timer_remaining_norm", 1),
    ("clock_pair", 2),
    ("x_key_onehot_valid", NUM_KEYS + 1),
    ("x_val_onehot_valid", NUM_VALUES + 1),
    ("x_residue_onehot_valid", MAX_PERIOD + 1),
    ("T_val_onehot_valid", NUM_VALUES + 2),
    ("T_flag_valid", 2),
    ("T_residue_onehot_valid", MAX_PERIOD + 1),
]
FEATURE_WIDTH: int = sum(w for _, w in FEATURE_SCHEMA)


def feature_schema_hash() -> str:
    """Stable SHA-256 hash of the frozen feature schema."""
    payload = json.dumps(FEATURE_SCHEMA).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def extract_features(w: ExecutionContext, arm: ArmMode = "state_conditioned") -> np.ndarray:
    """Extract fixed-width observation vector f(w) according to arm contract."""
    f = np.zeros(FEATURE_WIDTH, dtype=np.float32)
    if arm in ("mask_only", "token_mask_audit"):
        return f

    idx = 0
    # 1. microstep_onehot (B)
    if 0 <= w.b < DEFAULT_B:
        f[idx + w.b] = 1.0
    idx += DEFAULT_B

    # 2. consumed (1)
    f[idx] = 1.0 if w.consumed else 0.0
    idx += 1

    # 3. reg_init_bits (5)
    if arm == "state_conditioned":
        f[idx + 0] = 1.0 if w.R.trig_key is not None else 0.0
        f[idx + 1] = 1.0 if w.R.trig_val is not None else 0.0
        f[idx + 2] = 1.0 if w.R.dest_key is not None else 0.0
        f[idx + 3] = 1.0 if w.R.delay is not None else 0.0
        f[idx + 4] = 1.0 if w.R.period is not None else 0.0
    idx += 5

    # 4. timer_active (1) & 5. timer_remaining_norm (1) & 6. clock_pair (2)
    if arm == "state_conditioned":
        f[idx] = 1.0 if w.R.timer_active else 0.0
        f[idx + 1] = float(w.R.timer_remaining) / 4.0
        f[idx + 2] = float(w.Q.pair[0])
        f[idx + 3] = float(w.Q.pair[1])
    idx += 4

    # 7. x_key_onehot_valid (5)
    if w.x.key is not None:
        f[idx + int(w.x.key)] = 1.0
        f[idx + NUM_KEYS] = 1.0
    idx += NUM_KEYS + 1

    # 8. x_val_onehot_valid (17)
    if w.x.value is not None:
        f[idx + int(w.x.value)] = 1.0
        f[idx + NUM_VALUES] = 1.0
    idx += NUM_VALUES + 1

    # 9. x_residue_onehot_valid (20)
    if w.x.residue is not None:
        f[idx + int(w.x.residue)] = 1.0
        f[idx + MAX_PERIOD] = 1.0
    idx += MAX_PERIOD + 1

    # 10. T_val_onehot_valid (18)
    if arm == "state_conditioned" and w.T.val is not None:
        f[idx + int(w.T.val)] = 1.0
        f[idx + NUM_VALUES + 1] = 1.0
    idx += NUM_VALUES + 2

    # 11. T_flag_valid (2)
    if arm == "state_conditioned" and w.T.flag is not None:
        f[idx] = 1.0 if w.T.flag else 0.0
        f[idx + 1] = 1.0
    idx += 2

    # 12. T_residue_onehot_valid (20)
    if arm == "state_conditioned" and w.T.residue is not None:
        f[idx + int(w.T.residue)] = 1.0
        f[idx + MAX_PERIOD] = 1.0
    idx += MAX_PERIOD + 1

    assert idx == FEATURE_WIDTH
    return f


class InstructionPolicy(nn.Module):
    """Linear + token-lookup instruction selector: l_a = L[t, a] + w_a^T f(w) + beta_a."""

    def __init__(
        self,
        num_token_types: int = len(TOKEN_TYPE_LIST),
        num_actions: int = CATALOG_SIZE,
        feature_width: int = FEATURE_WIDTH,
        arm: ArmMode = "state_conditioned",
    ) -> None:
        super().__init__()
        self.num_token_types = num_token_types
        self.num_actions = num_actions
        self.feature_width = feature_width
        self.arm: ArmMode = arm

        self.token_lookup = nn.Parameter(torch.zeros(num_token_types, num_actions))
        self.linear = nn.Linear(feature_width, num_actions, bias=True)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(
        self,
        token_type_ids: torch.Tensor,
        features: torch.Tensor,
        valid_masks: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked log-probabilities [B, A]."""
        if self.arm == "mask_only":
            logits = self.linear.bias.unsqueeze(0).expand(token_type_ids.shape[0], -1)
        elif self.arm == "token_mask_audit":
            logits = self.token_lookup[token_type_ids] + self.linear.bias.unsqueeze(0)
        else:
            logits = self.token_lookup[token_type_ids] + self.linear(features)

        logits = logits.masked_fill(~valid_masks, float("-inf"))
        return torch.log_softmax(logits, dim=-1)

    @torch.no_grad()
    def select_action(self, w: ExecutionContext, mask: np.ndarray, deterministic: bool = True) -> int:
        """Select a single valid action ID for execution context w."""
        tt_id = torch.tensor([TOKEN_TYPE_TO_ID[w.x.token_type]], dtype=torch.long)
        feat = torch.from_numpy(extract_features(w, self.arm)).unsqueeze(0)
        m_t = torch.from_numpy(mask).unsqueeze(0)
        log_probs = self.forward(tt_id, feat, m_t)[0]
        if deterministic:
            return int(torch.argmax(log_probs).item())
        probs = torch.exp(log_probs)
        return int(torch.multinomial(probs, num_samples=1).item())

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LinearValueBaseline(nn.Module):
    """Disjoint linear value critic V(w) = v_w^T f(w) + v_b."""

    def __init__(self, feature_width: int = FEATURE_WIDTH) -> None:
        super().__init__()
        self.linear = nn.Linear(feature_width, 1, bias=True)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features).squeeze(-1)
