"""Section 5.4: typed protected placeholders, lifecycle, BLOCKED propagation,
cycle rejection and certified fixed-point regions."""
from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, Callable


class S(enum.Enum):
    RESERVED = "RESERVED"
    RESOLVING = "RESOLVING"
    CANDIDATE = "CANDIDATE"
    VERIFIED = "VERIFIED"
    RESOLVED = "RESOLVED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"


LEGAL = {
    S.RESERVED: {S.RESOLVING},
    S.RESOLVING: {S.CANDIDATE, S.RESERVED, S.FAILED},
    S.CANDIDATE: {S.VERIFIED, S.RESERVED, S.FAILED},
    S.VERIFIED: {S.RESOLVED},
    S.RESOLVED: set(),
    S.FAILED: set(),
    S.BLOCKED: {S.RESERVED},  # resume once an alternative binding verifies
}


class LifecycleError(Exception):
    pass


class UnresolvedRead(Exception):
    pass


@dataclass
class Placeholder:
    id: str
    tau: type
    pre: Callable[[dict], bool]
    post: Callable[[Any], bool]
    deps: tuple[str, ...]
    budget: int
    status: S = S.RESERVED
    version: int = 1
    value: Any = None
    spent: int = 0
    retries_left: int = 2

    def move(self, to: S):
        if to not in LEGAL[self.status]:
            raise LifecycleError(f"{self.id}: {self.status.value}->{to.value}")
        self.status = to

    def concrete(self):
        if self.status is not S.RESOLVED:
            raise UnresolvedRead(self.id)
        return self.value


class Graph:
    """Placeholder dependency graph. Only `runtime_publish` may set RESOLVED."""

    def __init__(self):
        self.nodes: dict[str, Placeholder] = {}
        self.alt: dict[str, list[tuple[str, ...]]] = {}  # alternative dep bindings

    def add(self, p: Placeholder, alternatives: list[tuple[str, ...]] | None = None):
        trial = dict(self.nodes)
        trial[p.id] = p
        if _has_cycle(trial):
            raise LifecycleError(f"cycle introduced by {p.id}")
        self.nodes[p.id] = p
        self.alt[p.id] = list(alternatives or [])

    def ready(self, pid) -> bool:
        p = self.nodes[pid]
        return p.status is S.RESERVED and all(
            self.nodes[d].status is S.RESOLVED for d in p.deps)

    def attempt(self, pid, resolver: Callable[[dict], Any], cost: int, ledger=None):
        """Run one resolver attempt. Charges cost to the slot and episode ledger."""
        p = self.nodes[pid]
        if not self.ready(pid):
            raise LifecycleError(f"{pid} not ready")
        if p.spent + cost > p.budget:
            p.move(S.RESOLVING)
            p.move(S.FAILED)
            self._block_dependents(pid)
            return p.status
        p.move(S.RESOLVING)
        p.spent += cost
        if ledger is not None:
            ledger.append(("slot", pid, cost))
        env = {d: self.nodes[d].concrete() for d in p.deps}
        if not p.pre(env):
            return self._fail(p)
        cand = resolver(env)
        p.move(S.CANDIDATE)
        if isinstance(cand, p.tau) and p.post(cand):
            p.move(S.VERIFIED)
            p.value = cand
            p.move(S.RESOLVED)  # runtime publication
            return p.status
        return self._fail(p)

    def _fail(self, p: Placeholder):
        if p.retries_left > 0:
            p.retries_left -= 1
            p.move(S.RESERVED)
        else:
            p.move(S.FAILED)
            self._block_dependents(p.id)
        return p.status

    def _block_dependents(self, failed_id):
        changed = True
        while changed:
            changed = False
            for q in self.nodes.values():
                if q.status not in (S.RESERVED,):
                    continue
                bad = [d for d in q.deps
                       if self.nodes[d].status in (S.FAILED, S.BLOCKED)]
                if not bad:
                    continue
                for alt in self.alt.get(q.id, []):
                    if all(self.nodes[d].status not in (S.FAILED, S.BLOCKED) for d in alt):
                        q.deps = tuple(alt)
                        break
                else:
                    q.status = S.BLOCKED
                    changed = True

    def reopen(self, pid):
        """Reopening a FAILED slot requires a new version and dependent invalidation."""
        p = self.nodes[pid]
        if p.status is not S.FAILED:
            raise LifecycleError("only FAILED slots reopen")
        p.version += 1
        p.status = S.RESERVED
        p.value = None
        p.retries_left = 2
        for q in self.nodes.values():
            if q.status is S.BLOCKED:
                q.status = S.RESERVED


def _has_cycle(nodes: dict[str, Placeholder]) -> bool:
    color = {}

    def dfs(u):
        color[u] = 1
        for v in nodes[u].deps:
            if v not in nodes:
                continue
            c = color.get(v, 0)
            if c == 1 or (c == 0 and dfs(v)):
                return True
        color[u] = 2
        return False

    return any(color.get(n, 0) == 0 and dfs(n) for n in nodes)


def fixed_point(step: Callable, x0, cap: int, accept: Callable[[Any, Any, int], bool]):
    """Explicit recursive region: declared init, iteration, finite cap and a
    certified acceptance condition. Returns (value, certified)."""
    x = x0
    for i in range(cap):
        nx = step(x)
        if accept(x, nx, i):
            return nx, True
        x = nx
    return None, False  # reject overlay; dependent branch blocks
