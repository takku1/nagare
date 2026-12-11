"""Deterministic static instruction catalog and structural validity masks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Tuple
import numpy as np

from ldgn.types import ExecutionContext, TokenType


@dataclass(frozen=True)
class Instruction:
    """Fully specified instruction template."""

    opcode: str
    operands: Tuple[str, ...]
    destination: str
    parameters: Tuple[str, ...]
    id: int = -1

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "opcode": self.opcode,
            "operands": list(self.operands),
            "destination": self.destination,
            "parameters": list(self.parameters),
        }

    @property
    def label(self) -> str:
        ops = ",".join(self.operands)
        return f"{self.opcode}({ops})->{self.destination}" if ops else self.opcode


def build_catalog() -> Tuple[Instruction, ...]:
    """Enumerate all instruction templates in deterministic lexicographical order."""
    specs = [
        ("CLEAR_TIMER", (), "R.timer", ()),
        ("COMPARE", ("R.timer_remaining", "CONST_0"), "T.flag", ()),
        ("COMPARE", ("T.residue", "CONST_0"), "T.flag", ()),
        ("COMPARE", ("T.residue", "X.residue"), "T.flag", ()),
        ("COMPARE", ("T.val", "R.trig_val"), "T.flag", ()),
        ("CLEANUP", ("T.vec",), "T.val", ()),
        ("EMIT", ("CONST_EMPTY",), "OUT", ()),
        ("EMIT", ("T.val",), "OUT", ()),
        ("LOAD_CONFIG", ("X.config",), "R,Q", ()),
        ("NOOP", (), "NONE", ()),
        ("OVERWRITE", ("R.dest_key", "X.value"), "M", ()),
        ("OVERWRITE", ("X.key", "X.value"), "M", ()),
        ("PROJECT", ("Q.pair",), "T.residue", ()),
        ("ROTATE", ("Q.pair",), "Q.pair", ()),
        ("SELECT", ("T.flag", "T.val", "CONST_EMPTY"), "T.val", ()),
        ("SET_TIMER", ("R.delay",), "R.timer", ()),
        ("STOP", (), "NONE", ()),
        ("TICK", ("R.timer",), "R.timer", ()),
        ("UNBIND", ("R.dest_key",), "T.vec", ()),
        ("UNBIND", ("R.trig_key",), "T.vec", ()),
        ("UNBIND", ("X.key",), "T.vec", ()),
    ]
    specs.sort(key=lambda s: (s[0], s[1], s[2], s[3]))
    return tuple(
        Instruction(opcode=s[0], operands=s[1], destination=s[2], parameters=s[3], id=i)
        for i, s in enumerate(specs)
    )


CATALOG: Tuple[Instruction, ...] = build_catalog()
CATALOG_SIZE: int = len(CATALOG)
LABEL_TO_ID: dict[str, int] = {inst.label: inst.id for inst in CATALOG}


def catalog_hash(catalog: Tuple[Instruction, ...] = CATALOG) -> str:
    """Stable SHA-256 hash of the frozen ordered catalog."""
    payload = json.dumps([inst.to_dict() for inst in catalog], sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def is_structurally_valid(inst: Instruction, w: ExecutionContext) -> bool:
    """Pure structural validity check (never inspects values or task predicates)."""
    if w.terminal:
        return False

    op = inst.opcode
    if op in ("STOP", "NOOP"):
        return True
    if op == "EMIT":
        if w.x.token_type != TokenType.QUERY:
            return False
        if inst.operands[0] == "T.val":
            return w.T.val is not None
        return True
    if op == "LOAD_CONFIG":
        return w.x.token_type == TokenType.CONFIG
    if op == "ROTATE":
        return w.x.token_type == TokenType.EVENT and not w.consumed
    if op == "PROJECT":
        return w.Q.period > 0
    if op == "UNBIND":
        ref = inst.operands[0]
        if ref == "X.key":
            return w.x.key is not None
        if ref == "R.trig_key":
            return w.R.trig_key is not None
        if ref == "R.dest_key":
            return w.R.dest_key is not None
        return False
    if op == "CLEANUP":
        return w.T.vec is not None and w.T.unbound_key is not None
    if op == "COMPARE":
        lhs, rhs = inst.operands
        if lhs == "T.val" and rhs == "R.trig_val":
            return w.T.val is not None and w.R.trig_val is not None
        if lhs == "T.residue" and rhs == "X.residue":
            return w.T.residue is not None and w.x.residue is not None
        if lhs == "T.residue" and rhs == "CONST_0":
            return w.T.residue is not None
        if lhs == "R.timer_remaining" and rhs == "CONST_0":
            return True
        return False
    if op == "SELECT":
        return w.T.flag is not None and w.T.val is not None
    if op == "OVERWRITE":
        k_ref, _ = inst.operands
        if w.x.value is None:
            return False
        if k_ref == "X.key":
            return w.x.key is not None
        if k_ref == "R.dest_key":
            return w.R.dest_key is not None
        return False
    if op == "SET_TIMER":
        return w.R.delay is not None
    if op == "TICK":
        return w.x.token_type == TokenType.EVENT and not w.consumed
    if op == "CLEAR_TIMER":
        return True
    return False


def valid_mask(w: ExecutionContext, catalog: Tuple[Instruction, ...] = CATALOG) -> np.ndarray:
    """Boolean mask of shape (len(catalog),) for structurally valid instructions."""
    return np.array([is_structurally_valid(inst, w) for inst in catalog], dtype=bool)
