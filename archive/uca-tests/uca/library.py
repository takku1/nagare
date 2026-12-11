"""Procedure formation pipeline (rev6 Section 30).

extraction -> generalization -> contract -> qualification -> economics ->
probation -> promotion/retirement. Qualification is exact (polynomial identity
over symbolic parameters); a cached input->output table can never qualify."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import fabric as F

PX, PY, PZ = F.pvar(0), F.pvar(1), F.pvar(2)


@dataclass
class Candidate:
    kind: str               # "procedure" | "cache"
    op1: str | None = None
    op2: str | None = None
    table: dict = field(default_factory=dict)   # cache only: inputs -> output
    shape: tuple = ()       # parameter wiring: which contributing arg feeds which parameter


@dataclass
class Contract:
    params: tuple = ("int", "int", "int")
    result: str = "int"
    pre: str = "all integers"
    post: dict | None = None   # exact polynomial in parameters
    effects: tuple = ()


def extract(contributing):
    """Committed derivation subgraph of an accepted episode -> candidate.
    Accepts out=op2(t0, x) with t0=op1(a,b); other shapes are not two-op motifs."""
    out = contributing.get("out")
    t0 = contributing.get("t0")
    if not out or not t0 or out[0] not in F.OPS or t0[0] not in F.OPS:
        return None
    if out[1] == "t0":
        z = out[2]
    elif out[2] == "t0" and out[0] in ("add", "mul"):   # commutative: normalize
        z = out[1]
    else:
        return None                                     # z - t0 is a different motif
    return Candidate("procedure", op1=t0[0], op2=out[0], shape=(t0[1], t0[2], z))


def generalize(c):
    """Replace instance identities by typed parameters x, y, z (operations kept)."""
    return Candidate("procedure", op1=c.op1, op2=c.op2)


def contract_of(c):
    if c.kind != "procedure":
        return Contract(post=None)
    return Contract(post=F.POPS[c.op2](F.POPS[c.op1](PX, PY), PZ))


def qualify(c, contract):
    """Sound rule only: the body's polynomial must equal the postcondition over
    symbolic parameters. A cache has no body to prove, so it never qualifies."""
    if c.kind != "procedure" or contract.post is None:
        return False, "no provable body (memorization rejected)"
    body = F.Procedure("p", c.op1, c.op2).poly(PX, PY, PZ)
    return body == contract.post, "polynomial identity"


@dataclass
class Entry:
    proc: F.Procedure
    tier: str = "probation"
    uses: int = 0
    saved: float = 0.0
    cost: float = 0.0


class Library:
    def __init__(self, probation_uses=20, discovery_cost=0.0):
        self.entries: dict[str, Entry] = {}
        self.probation_uses = probation_uses
        self.discovery_cost = discovery_cost

    def snapshot(self):
        return [e.proc for e in self.entries.values() if e.tier in ("probation", "promoted")]

    def admit(self, cand, qualification_cost=1.0):
        con = contract_of(generalize(cand) if cand.kind == "procedure" else cand)
        ok, why = qualify(generalize(cand) if cand.kind == "procedure" else cand, con)
        if not ok:
            return ok, why
        name = f"p_{cand.op1}_{cand.op2}"
        if name in self.entries:
            return ok, why
        self.entries[name] = Entry(F.Procedure(name, cand.op1, cand.op2), cost=qualification_cost)
        return ok, why

    def record_use(self, name, saving):
        e = self.entries[name]
        e.uses += 1; e.saved += saving
        if e.tier == "probation" and e.uses >= self.probation_uses:
            e.tier = "promoted" if e.saved > e.cost else "archived"
