"""Typed state, token schemas, and execution context for LDGN 2.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import numpy as np


NUM_KEYS = 4
NUM_VALUES = 16
EMPTY_VALUE = 16
VALID_DELAYS = (1, 2, 3, 4)
VALID_PERIODS = (8, 13, 19)
DEFAULT_B = 8
DEFAULT_D = 32
DEFAULT_S = 1
EPS_FP32 = 1e-8


class TokenType(str, Enum):
    CONFIG = "CONFIG"
    WRITE = "WRITE"
    ARM = "ARM"
    EVENT = "EVENT"
    QUERY = "QUERY"


TOKEN_TYPE_LIST = (
    TokenType.CONFIG,
    TokenType.WRITE,
    TokenType.ARM,
    TokenType.EVENT,
    TokenType.QUERY,
)
TOKEN_TYPE_TO_ID = {t: i for i, t in enumerate(TOKEN_TYPE_LIST)}


@dataclass(frozen=True)
class Token:
    """Immutable external token with typed optional payload fields."""

    token_type: TokenType
    key: Optional[int] = None
    value: Optional[int] = None
    trigger_key: Optional[int] = None
    trigger_value: Optional[int] = None
    dest_key: Optional[int] = None
    delay: Optional[int] = None
    period: Optional[int] = None
    residue: Optional[int] = None


@dataclass
class ClockState:
    """Partition Q: unit real pair clock with period metadata."""

    pair: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0], dtype=np.float32)
    )
    period: int = 8
    advances: int = 0

    def clone(self) -> ClockState:
        return ClockState(
            pair=self.pair.copy(),
            period=self.period,
            advances=self.advances,
        )


@dataclass
class RegisterState:
    """Partition R: typed persistent registers."""

    trig_key: Optional[int] = None
    trig_val: Optional[int] = None
    dest_key: Optional[int] = None
    delay: Optional[int] = None
    period: Optional[int] = None
    timer_active: bool = False
    timer_remaining: int = 0

    def clone(self) -> RegisterState:
        return RegisterState(
            trig_key=self.trig_key,
            trig_val=self.trig_val,
            dest_key=self.dest_key,
            delay=self.delay,
            period=self.period,
            timer_active=self.timer_active,
            timer_remaining=self.timer_remaining,
        )


@dataclass
class TempState:
    """Partition T: temporary typed registers cleared per token."""

    val: Optional[int] = None
    flag: Optional[bool] = None
    vec: Optional[np.ndarray] = None
    unbound_key: Optional[int] = None
    residue: Optional[int] = None

    def clear(self) -> None:
        self.val = None
        self.flag = None
        self.vec = None
        self.unbound_key = None
        self.residue = None

    def clone(self) -> TempState:
        return TempState(
            val=self.val,
            flag=self.flag,
            vec=None if self.vec is None else self.vec.copy(),
            unbound_key=self.unbound_key,
            residue=self.residue,
        )


@dataclass
class MemoryState:
    """Partition M: binding bank [S, D, 2], occupancy, and private overwrite ledger."""

    bank: np.ndarray
    occupancy: np.ndarray
    ledger: np.ndarray
    kv_mode: bool = False
    kv_store: dict[int, int] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        S: int = DEFAULT_S,
        D: int = DEFAULT_D,
        kv_mode: bool = False,
        dtype: np.dtype = np.float32,
    ) -> MemoryState:
        return cls(
            bank=np.zeros((S, D, 2), dtype=dtype),
            occupancy=np.zeros((S, NUM_KEYS), dtype=bool),
            ledger=np.full((S, NUM_KEYS), -1, dtype=np.int32),
            kv_mode=kv_mode,
            kv_store={},
        )

    def clone(self) -> MemoryState:
        return MemoryState(
            bank=self.bank.copy(),
            occupancy=self.occupancy.copy(),
            ledger=self.ledger.copy(),
            kv_mode=self.kv_mode,
            kv_store=dict(self.kv_store),
        )


@dataclass
class JournalState:
    """Partition J: transaction journal metadata (executor-private)."""

    writes: list[tuple[int, int, int]] = field(default_factory=list)  # (token_idx, key, val)
    snapshot: Optional[tuple[ClockState, MemoryState, RegisterState]] = None

    def clone(self) -> JournalState:
        return JournalState(
            writes=list(self.writes),
            snapshot=None,
        )


@dataclass
class ExecutionContext:
    """Canonical execution context w = (x, b, B, Q, M, R, T, J, consumed, terminal)."""

    x: Token
    b: int
    B: int
    Q: ClockState
    M: MemoryState
    R: RegisterState
    T: TempState
    J: JournalState
    consumed: bool = False
    terminal: bool = False
    emitted_value: Optional[int] = None
    failure_reason: Optional[str] = None
    token_idx: int = 0
