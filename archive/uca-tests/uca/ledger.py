"""The cost ledger (rev11 Section 2.2: S2, S18, S19, S20).

Each event is one operation actually performed, recorded once with a kind, the derivation node it
materializes (if any), and its costs in both units. During search every event is charged
provisionally at lam * c_search. At termination ``settle`` charges each node of the returned
derivation x at c_exec exactly once: at its first materialization if search produced it, else at
execution. Every other event keeps its search charge, so a second materialization of the same node
is a real extra operation and stays charged.

Mid-search decisions need charges that are lower bounds whichever way an event settles, so they use
``kappa_min(e) = min(lam * c_search, c_exec)``.

A failed task costs its spent ledger plus a preregistered penalty (default: the budget in ledger
units), so a component cannot look cheap by failing fast (S20).
"""
from __future__ import annotations

from dataclasses import dataclass, field

KINDS = ("candidate", "check", "materialize", "verify", "retain", "revalidate", "prune")


@dataclass(frozen=True)
class Event:
    kind: str
    node: object = None          # derivation node materialized, for kind == "materialize"
    c_search: float = 1.0        # in search units (checks)
    c_exec: float = 1.0          # in execution units (operations)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown event kind {self.kind!r}")


@dataclass
class Ledger:
    lam: float = 1.0
    events: list = field(default_factory=list)

    def charge(self, e: Event) -> float:
        """Record e once; return its provisional charge."""
        self.events.append(e)
        return self.lam * e.c_search

    def kappa_min(self, e: Event) -> float:
        return min(self.lam * e.c_search, e.c_exec)

    @property
    def provisional(self) -> float:
        return sum(self.lam * e.c_search for e in self.events)

    def settle(self, x_exec: dict) -> dict:
        """x_exec maps each node of the returned derivation to its execution cost. Returns the settled
        totals: weighted total, the execution part, the search part, and both unweighted counts."""
        seen = set()
        exec_part = search_part = 0.0
        for e in self.events:
            if e.kind == "materialize" and e.node in x_exec and e.node not in seen:
                seen.add(e.node)
                exec_part += x_exec[e.node]
            else:
                search_part += self.lam * e.c_search
        unmaterialized = {n: c for n, c in x_exec.items() if n not in seen}
        exec_part += sum(unmaterialized.values())
        return {"total": exec_part + search_part, "exec": exec_part, "search": search_part,
                "search_unweighted": sum(e.c_search for e in self.events
                                         if not (e.kind == "materialize" and e.node in seen)),
                "charged_at_execution": sorted(map(str, unmaterialized)), "events": len(self.events)}

    def failed(self, penalty: float) -> float:
        """Cost of a task that ended without an accepted derivation (S20): spent ledger + penalty."""
        return self.provisional + penalty

