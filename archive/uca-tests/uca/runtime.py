"""Sections 7, 10, 12, 14: bounded generation, legal-subset softmax, reservation
ledger, enforced caps, transactional attempts, progress detection, terminal output.

Costs are integer units charged through a Meter. An action's `run` receives a
meter and must call meter.charge(k) for every unit of work; the runtime (not the
action) enforces the reservation, so predicted costs never authorise overrun.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable


class CapExceeded(Exception):
    pass


class Meter:
    def __init__(self, cap: int):
        self.cap = cap
        self.used = 0

    def charge(self, k: int = 1):
        if k < 0:
            raise ValueError("negative charge")
        if self.used + k > self.cap:
            self.used = self.cap  # consumed up to the enforcement point
            raise CapExceeded()
        self.used += k


class Ledger:
    """B_{t+1} = B_t - c_t with atomic reservations and a protected reserve."""

    def __init__(self, budget: int, protected: int):
        if protected > budget:
            raise ValueError("cannot reserve cleanup/terminal capacity")
        self.budget = budget
        self.protected = protected
        self.reserved = 0
        self.spent = 0
        self.entries: list[tuple[str, int, str]] = []
        self.overhead = 0
        self.productive = 0

    @property
    def unreserved(self) -> int:
        return self.budget - self.spent - self.reserved - self.protected

    def reserve(self, k: int) -> bool:
        if k <= 0 or k > self.unreserved:
            return False
        self.reserved += k
        return True

    def settle(self, reserved: int, used: int, stage: str, partition: str):
        """Single settlement per stage; releases the unused remainder."""
        if used > reserved:
            raise RuntimeError("integrity: settlement exceeds reservation")
        self.reserved -= reserved
        self.spent += used
        self.entries.append((stage, used, partition))
        if partition == "productive":
            self.productive += used
        else:
            self.overhead += used

    def spend_protected(self, k: int, stage: str):
        k = min(k, self.protected)
        self.protected -= k
        self.spent += k
        self.overhead += k
        self.entries.append((stage, k, "overhead"))


@dataclass
class Action:
    name: str
    est_cost: int
    run: Callable[[dict, Meter], dict]  # returns proposed new state (overlay)
    features: tuple = ()
    precondition: Callable[[dict], bool] = lambda s: True


@dataclass
class Result:
    status: str  # Exact | Bounded | Partial | Abstained | Failed
    y: Any
    reason: str
    iterations: int
    ledger: Ledger
    log: list = field(default_factory=list)


def softmax_legal(scores: dict[str, float], legal: set[str], T: float = 1.0):
    if T <= 0:
        raise ValueError("temperature must be positive")
    keys = [k for k in scores if k in legal]
    if not keys:
        return {}
    mx = max(scores[k] for k in keys)
    ex = {k: math.exp((scores[k] - mx) / T) for k in keys}
    Z = sum(ex.values())
    return {k: ex[k] / Z for k in keys}


def fingerprint(state: dict) -> str:
    rel = {k: v for k, v in state.items() if not k.startswith("_")}
    return hashlib.sha256(repr(sorted(rel.items())).encode()).hexdigest()


class Runtime:
    """Reference loop of Section 14 over a dict-valued committed state."""

    def __init__(self, *, budget: int, protected: int, T_max: int, k_cap: int,
                 gen_cost: int, verify: Callable[[dict, dict], str],
                 objective: Callable[[dict], str | None],
                 scorer: Callable[[dict, Action], float],
                 retry_limit: int = 2, seed: int = 0, terminal_cost: int = 1,
                 greedy: bool = True):
        self.ledger = Ledger(budget, protected)
        self.T_max, self.k_cap, self.gen_cost = T_max, k_cap, gen_cost
        self.verify, self.objective, self.scorer = verify, objective, scorer
        self.retry_limit = retry_limit
        self.rng = random.Random(seed)
        self.terminal_cost = terminal_cost
        self.greedy = greedy

    def run(self, state: dict, generate: Callable[[dict], list[Action]]) -> Result:
        L = self.ledger
        committed = dict(state)
        snapshots: list[tuple[int, str, dict]] = []  # (rank, status, state)
        it = 0
        log = []
        fails: dict[tuple[str, str], int] = {}
        reason = "iteration_limit"
        while it < self.T_max:
            it += 1
            g_res = min(self.gen_cost, L.unreserved)
            if g_res <= 0 or not L.reserve(g_res):
                reason = "budget"
                break
            gm = Meter(g_res)
            try:
                cands = []
                for a in generate(committed):
                    if len(cands) >= self.k_cap:
                        break  # normal truncation, not CAP_EXCEEDED
                    gm.charge(1)
                    cands.append(a)
            except CapExceeded:
                L.settle(g_res, gm.used, "generate", "overhead")
                log.append((it, None, "CAP_EXCEEDED:generate"))
                continue
            L.settle(g_res, gm.used, "generate", "overhead")
            fp = fingerprint(committed)
            legal = {a.name for a in cands
                     if a.precondition(committed) and a.est_cost <= L.unreserved
                     and fails.get((fp, a.name), 0) < self.retry_limit}
            if not legal:
                reason = "no_legal_action"
                log.append((it, None, "no_legal"))
                break
            scores = {a.name: self.scorer(committed, a) for a in cands}
            pi = softmax_legal(scores, legal)
            if self.greedy:
                pick = max(pi, key=lambda k: (pi[k], k))
            else:
                r, acc, pick = self.rng.random(), 0.0, None
                for k in sorted(pi):
                    acc += pi[k]
                    if r <= acc:
                        pick = k
                        break
                pick = pick or sorted(pi)[-1]
            a = next(c for c in cands if c.name == pick)
            if not a.precondition(committed):
                raise RuntimeError("integrity: illegal action selected")
            x_res = min(a.est_cost, L.unreserved)
            if not L.reserve(x_res):
                log.append((it, a.name, "reserve_failed"))
                fails[(fp, a.name)] = fails.get((fp, a.name), 0) + 1
                continue
            m = Meter(x_res)
            overlay = None
            try:
                overlay = a.run(dict(committed), m)
                v = self.verify(committed, overlay)
            except CapExceeded:
                v = "CAP_EXCEEDED"
            if v == "valid" and overlay is not None:
                committed = overlay  # atomic publish
                L.settle(x_res, m.used, a.name, "productive")
                st = self.objective(committed)
                if st:
                    snapshots.append((len(snapshots), st, dict(committed)))
                log.append((it, a.name, "valid"))
                if st == "Exact":
                    reason = "goal"
                    break
            else:
                L.settle(x_res, m.used, a.name, "overhead")
                fails[(fp, a.name)] = fails.get((fp, a.name), 0) + 1
                log.append((it, a.name, v))
        # terminal selection inside protected capacity
        L.spend_protected(self.terminal_cost, "terminal")
        rank = {"Exact": 3, "Bounded": 2, "Partial": 1}
        if snapshots:
            best = max(snapshots, key=lambda s: (rank[s[1]], -s[0]))
            return Result(best[1], best[2], reason, it, L, log)
        return Result("Abstained", None, reason, it, L, log)
