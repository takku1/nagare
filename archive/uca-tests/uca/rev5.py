"""rev5 contracts R4-R8: strict improvement, cost provenance, enforcement tiers,
efficiency ratchet and the selection-overhead gate."""
from __future__ import annotations

import enum
from dataclasses import dataclass, field


# ---- R5 cost provenance --------------------------------------------------
class Prov(enum.Enum):
    DECLARED = "declared"
    MEASURED = "measured"


@dataclass(frozen=True)
class Cost:
    value: float
    prov: Prov


class ProvenanceError(Exception):
    pass


def claimable(*costs: Cost) -> bool:
    """Efficiency/break-even claims may use only measured costs."""
    return all(c.prov is Prov.MEASURED for c in costs)


def calibration_ok(declared: list[float], measured: list[float], tol: float) -> bool:
    """A declared model qualifies for a family if conservative (>= measured)
    or within tolerance of measured on every paired observation."""
    return all(d >= m or abs(d - m) <= tol * m for d, m in zip(declared, measured))


# ---- R4 strict improvement ------------------------------------------------
def select_representation(current: Cost, candidates: dict[str, Cost]):
    """Return the name of a candidate to commit, or None to keep the current form.

    Only strictly cheaper candidates at the same provenance level qualify."""
    same = {k: c for k, c in candidates.items() if c.prov is current.prov}
    if not same:
        return None
    best = min(same, key=lambda k: (same[k].value, k))
    return best if same[best].value < current.value else None


# ---- R6 enforcement tiers ----------------------------------------------
class Tier(enum.Enum):
    ENFORCED = "enforced"
    BOUNDED = "bounded"
    COOPERATIVE = "cooperative"
    MEASURED = "measured"


@dataclass(frozen=True)
class Limit:
    resource: str
    value: float
    tier: Tier

    def supports_hard_cap_claim(self) -> bool:
        return self.tier is Tier.ENFORCED


# ---- R7 efficiency ratchet -----------------------------------------------
@dataclass
class Ratchet:
    tolerance: float
    environment: str
    reference: float | None = None
    history: list = field(default_factory=list)

    def submit(self, measured: Cost, correct: bool, environment: str) -> bool:
        if measured.prov is not Prov.MEASURED:
            raise ProvenanceError("ratchet accepts measured costs only")
        if environment != self.environment:
            raise ValueError("environment changed; reset() with a reason first")
        ok = correct and (self.reference is None
                          or measured.value <= self.reference * (1 + self.tolerance))
        if ok:
            self.reference = measured.value if self.reference is None else min(self.reference, measured.value)
        self.history.append(("accept" if ok else "reject", measured.value, self.reference))
        return ok

    def reset(self, environment: str, reason: str):
        if not reason.strip():
            raise ValueError("reset requires a recorded reason")
        self.history.append(("reset", environment, reason))
        self.environment, self.reference = environment, None


# ---- R8 selection-overhead gate ------------------------------------------
@dataclass(frozen=True)
class Decision:
    path: str  # "cost_model" | "default" | "policy"
    choice: str
    selection_cost: float


def dispatch(model_choice, model_margin, margin_cert, saving_bound, default, sel_cost, policy,
             model_cost=1.0):
    """rev5 Section 7 gate: (1) qualified cost model with certified margin,
    (2) skip the policy when the achievable saving cannot repay it, (3) policy."""
    if model_choice is not None and model_margin is not None and abs(model_margin) > margin_cert:
        return Decision("cost_model", model_choice, model_cost)
    if saving_bound is not None and saving_bound <= sel_cost:
        return Decision("default", default, 0.0)
    return Decision("policy", policy(), sel_cost)
