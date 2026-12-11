"""LDGN 5.0 minimal implementation core.

This module is a thin, testable implementation of the candidate architecture in
ldgn-v5.0.html. It is intentionally small: it supplies completion-aware typed
instruction masks, typed updates, counterfactual credit, and replay-verified
program consolidation value decisions. It does not replace the frozen 2.1/3.0
baselines or claim that a full 5.0 stack already exists.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Typed state updates. The executor (not the policy) owns discrete commitment.
# ---------------------------------------------------------------------------

def scalar_retain(s: float, v: float, rho: float) -> float:
    """Bounded-real retention; rho is an operator parameter, not a universal gate."""
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [0, 1]")
    return float((1.0 - rho) * s + rho * v)


def hard_select(flag: bool, a, b):
    """Discrete update. Soft probabilities are uncertainty, not stored values."""
    return a if flag else b


def geodesic_phase(s: np.ndarray, v: np.ndarray, g: float) -> np.ndarray:
    """Norm-preserving interpolation between two unit phasors.

    s, v are [re, im] unit complex values. Antipodal ties (Re(v*conj(s))<=-1,
    Im(v*conj(s))=0) use the counterclockwise convention delta=+pi.
    """
    s = np.asarray(s, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if s.shape != (2,) or v.shape != (2,):
        raise ValueError("phase states must be [re, im] pairs")
    if abs(np.linalg.norm(s) - 1.0) > 1e-5 or abs(np.linalg.norm(v) - 1.0) > 1e-5:
        raise ValueError("phase update requires unit phasors")
    if not 0.0 <= g <= 1.0:
        raise ValueError("phase gate must lie in [0, 1]")
    dot = float(s[0] * v[0] + s[1] * v[1])
    cross = float(s[0] * v[1] - s[1] * v[0])
    delta = math.pi if dot <= -1.0 + 1e-12 and abs(cross) <= 1e-12 else math.atan2(cross, dot)
    n = math.cos(g * delta)
    m = math.sin(g * delta)
    out = np.array([s[0] * n - s[1] * m, s[0] * m + s[1] * n])
    if abs(np.linalg.norm(out) - 1.0) > 1e-9:
        raise AssertionError("geodesic update left the unit circle")
    return out


# ---------------------------------------------------------------------------
# Variable-length typed instruction grammar and completion-aware masks.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Field:
    name: str
    values: Tuple[object, ...]


@dataclass(frozen=True)
class OperatorSignature:
    name: str
    fields: Tuple[Field, ...] = ()
    # A callable receives a partial assignment and states the component-domain
    # relationships that must remain satisfiable. It never tests task semantics.
    compatible: Callable[[Dict[str, object]], bool] = lambda assignment: True


def _all_identical_for_binding(assignment: Dict[str, object]) -> bool:
    return True


OPERATOR_SIGNATURES: Dict[str, OperatorSignature] = {
    "STOP": OperatorSignature("STOP"),
    "ROLE_ROTATE": OperatorSignature(
        "ROLE_ROTATE",
        (Field("clock", ("clock_a", "clock_b")), Field("step", (1, 2, 3, 4))),
        lambda a: set(a) >= {"clock", "step"} or set(a) <= {"clock", "step"} or True,
    ),
    "BIND": OperatorSignature(
        "BIND",
        (Field("key", tuple(range(4))), Field("value", tuple(range(16)))),
    ),
    "COMPARE": OperatorSignature(
        "COMPARE",
        (Field("lhs", ("A", "B")), Field("rhs", ("A", "B")), Field("kind", ("eq", "ne", "lt", "gt"))),
        lambda a: ("lhs" not in a or "rhs" not in a or a["lhs"] != a["rhs"]),
    ),
    "WRITE": OperatorSignature(
        "WRITE",
        (Field("slot", tuple(range(4))), Field("value", tuple(range(16)))),
    ),
}


def completion_mask(
    operator: str,
    field_name: str,
    partial: Optional[Dict[str, object]] = None,
) -> List[object]:
    """Return candidates for field_name that can complete to a legal tuple.

    Enumerates the finite signature domains. A candidate is retained only if
    at least one full assignment satisfies OperatorSignature.compatible.
    """
    sig = OPERATOR_SIGNATURES.get(operator)
    if sig is None:
        raise ValueError(f"unknown operator: {operator}")
    partial = dict(partial or {})
    fields = {f.name: f for f in sig.fields}
    if field_name not in fields:
        raise ValueError(f"operator has no field {field_name}")
    others = [f for f in sig.fields if f.name not in set(partial) | {field_name}]
    keep: List[object] = []
    for candidate in fields[field_name].values:
        trial = {**partial, field_name: candidate}
        domains = [o.values for o in others]
        found = False
        for values in itertools.product(*domains) if domains else [()]:
            filled = {**trial, **{f.name: v for f, v in zip(others, values)}}
            if sig.compatible(filled):
                found = True
                break
        if found:
            keep.append(candidate)
    return keep


def legal_complete_instructions() -> Dict[str, List[Dict[str, object]]]:
    """Enumerate all complete legal instructions for the small initial grammar."""
    result: Dict[str, List[Dict[str, object]]] = {}
    for name, sig in OPERATOR_SIGNATURES.items():
        tuples = []
        for values in itertools.product(*(f.values for f in sig.fields)) if sig.fields else [()]:
            assignment = {f.name: v for f, v in zip(sig.fields, values)}
            if sig.compatible(assignment):
                tuples.append(assignment)
        result[name] = tuples
    return result


# ---------------------------------------------------------------------------
# Counterfactual advantage for small enumerable candidate actions.
# ---------------------------------------------------------------------------

def counterfactual_advantages(
    rewards: np.ndarray,
    costs: np.ndarray,
    *,
    costs_included: bool = True,
) -> np.ndarray:
    """Group-relative advantages. Costs enter Q, matching the lexicographic objective."""
    r = np.asarray(rewards, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)
    if r.shape != c.shape or r.ndim != 1 or r.size == 0:
        raise ValueError("rewards and costs must be matching non-empty 1-D arrays")
    q = r - (c - c.min()) if costs_included else r
    mean = q.mean()
    return q - mean


def normalise_advantages(advantages: np.ndarray) -> np.ndarray:
    a = np.asarray(advantages, dtype=np.float64)
    std = a.std()
    if std <= 1e-12:
        return np.zeros_like(a)
    return (a - a.mean()) / std


# ---------------------------------------------------------------------------
# Consolidation / reusable options.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PrimitiveProgram:
    name: str
    tested_equivalent: bool = False
    changes_semantics: bool = False
    expected_uses: int = 0
    discovery_cost: float = 0.0
    primitive_cost: float = 0.0
    compiled_cost: float = 0.0
    maintenance_cost: float = 0.0

    def net_value(self) -> float:
        return (self.expected_uses * (self.primitive_cost - self.compiled_cost)
                - self.discovery_cost - self.maintenance_cost)

    def break_even_uses(self) -> float | None:
        delta = self.primitive_cost - self.compiled_cost
        if delta <= 0:
            return None
        return math.ceil((self.discovery_cost + self.maintenance_cost) / delta)


def promote_option(program: PrimitiveProgram) -> bool:
    """Promote only bit-identical verified, positive-value programs."""
    return (program.tested_equivalent and not program.changes_semantics
            and program.net_value() > 0.0)


def program_manifest(program: PrimitiveProgram) -> dict:
    payload = {
        "name": program.name,
        "tested_equivalent": program.tested_equivalent,
        "changes_semantics": program.changes_semantics,
        "expected_uses": program.expected_uses,
        "costs": [program.discovery_cost, program.primitive_cost,
                  program.compiled_cost, program.maintenance_cost],
    }
    payload["hash"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    payload["net_value"] = program.net_value()
    return payload
