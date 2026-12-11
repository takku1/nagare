"""rev5 substrate prototype (superseded by uca.fabric in rev6) on the UCA runtime.

Units u_i = (h, x, d, q) share parameters. Edges are typed neural / math /
contract; only math and contract edges drive invalidation. Proposals run in
Part I overlays, arbitration is deterministic, and the step verifier is
goal-blind (it checks that a write equals op(read values) with legal types;
it never sees the target). Goal satisfaction is checked only at termination.

Task family (learnability gate, Section 27): inputs in0..in2 are immutable
integers; the goal expression  out = op2(op1(in_a, in_b), in_c)  is part of the
task input. Slot units t0 and out propose (op, src1, src2) or abstain.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

import numpy as np

from .core import Capability, Region, Store

OPS = {"add": lambda a, b: a + b, "mul": lambda a, b: a * b, "sub": lambda a, b: a - b}
OPN = list(OPS)
SRCS = ["in0", "in1", "in2", "t0"]
SLOTS = ["t0", "out"]
ACTIONS = [("abstain", None, None)] + [(o, a, b) for o in OPN for a in SRCS for b in SRCS]
CAPS = {Capability(op, r) for op in ("read", "write") for r in Region if r is not Region.IMMUTABLE}
CAPS |= {Capability("read", Region.IMMUTABLE)}
FEAT = len(OPN) + 2 * len(SRCS)  # per-slot goal encoding width


@dataclass
class Task:
    inputs: tuple[int, int, int]
    op1: str
    a: str
    b: str
    op2: str
    c: str

    def target(self):
        v = dict(zip(["in0", "in1", "in2"], self.inputs))
        return OPS[self.op2](OPS[self.op1](v[self.a], v[self.b]), v[self.c])

    def slot_goal(self, slot):
        return (self.op1, self.a, self.b) if slot == "t0" else (self.op2, "t0", self.c)


def sample_task(rng, combos):
    op1, op2 = rng.choice(combos)
    a, b, c = (rng.choice(["in0", "in1", "in2"]) for _ in range(3))
    return Task(tuple(rng.randint(-10**6, 10**6) for _ in range(3)), op1, a, b, op2, c)


def all_combos():
    return list(itertools.product(OPN, OPN))


# ---- encoding ---------------------------------------------------------------
def enc_goal(task, slot):
    op, s1, s2 = task.slot_goal(slot)
    v = np.zeros(FEAT)
    v[OPN.index(op)] = 1
    v[len(OPN) + SRCS.index(s1)] = 1
    v[len(OPN) + len(SRCS) + SRCS.index(s2)] = 1
    return v


def enc_action(act):
    v = np.zeros(1 + FEAT)
    op, s1, s2 = act
    if op == "abstain":
        v[0] = 1
        return v
    v[1 + OPN.index(op)] = 1
    v[1 + len(OPN) + SRCS.index(s1)] = 1
    v[1 + len(OPN) + len(SRCS) + SRCS.index(s2)] = 1
    return v


ACT_ENC = np.array([enc_action(a) for a in ACTIONS])


@dataclass
class Params:
    """Shared parameters: neural update and bilinear proposal scorer."""
    W_upd: np.ndarray
    W_score: np.ndarray  # (1+FEAT) x (H)
    H: int

    @staticmethod
    def init(seed, H=16):
        r = np.random.default_rng(seed)
        return Params(r.normal(size=(H, 2 * FEAT + 1)) * 0.3, r.normal(size=(1 + FEAT, H)) * 0.1, H)


# ---- substrate ---------------------------------------------------------------
@dataclass
class Unit:
    slot: str
    h: np.ndarray
    q: str = "unresolved"


@dataclass
class Edges:
    neural: set = field(default_factory=set)
    math: set = field(default_factory=set)      # derived from committed deps only
    contract: set = field(default_factory=set)


def legal(store: Store, slot, act):
    op, s1, s2 = act
    if op == "abstain":
        return True
    ids = set(store.ids())
    return s1 in ids and s2 in ids and slot not in (s1, s2)


def goal_blind_verify(read_vals, op, written):
    """Validity only: the written value is op applied to the read values."""
    return isinstance(written, int) and OPS[op](*read_vals) == written


def run_episode(task: Task, mode: str, params: Params | None, *, steps=6, rng=None,
                temperature=1.0, goal_aware=False, edges: Edges | None = None):
    """Returns dict(success, proposals, commits, denied, log). mode: policy|uniform."""
    rng = rng or random.Random(0)
    s = Store()
    for i, v in enumerate(task.inputs):
        s.seed(f"in{i}", "int", v)
    edges = edges or Edges(neural={("t0", "out"), ("out", "t0")})
    units = {sl: Unit(sl, np.zeros(params.H if params else 1)) for sl in SLOTS}
    proposals = commits = 0
    last = {}
    for t in range(steps):
        # fast: neural propagation along neural edges only
        if params is not None:
            new = {}
            for sl, u in units.items():
                nb = [a for (a, b) in edges.neural if b == sl]
                msg = np.mean([units[a].h for a in nb], 0) if nb else np.zeros(params.H)
                new[sl] = np.tanh(params.W_upd @ _unit_input(task, sl, msg, params.H))
            for sl in units:
                units[sl].h = new[sl]
        # intermediate: proposals, deterministic arbitration by slot order
        props = []
        for sl in SLOTS:
            cands = [a for a in ACTIONS if legal(s, sl, a)]
            if mode == "uniform" or params is None:
                act = rng.choice(cands)
            else:
                idx = [ACTIONS.index(a) for a in cands]
                sc = ACT_ENC[idx] @ params.W_score @ units[sl].h / temperature
                p = np.exp(sc - sc.max()); p /= p.sum()
                act = cands[int(np.argmax(p))] if temperature <= 0.05 else cands[rng.choices(range(len(cands)), p)[0]]
            props.append((sl, act))
        for sl, (op, s1, s2) in props:
            if op == "abstain":
                continue
            proposals += 1
            o = s.overlay(CAPS)
            vals = [o.read(s.handle(x)) for x in (s1, s2)]
            val = OPS[op](*vals)
            o.write(sl, "int", val, region=Region.WORKING, deps=(s1, s2))
            ok = goal_blind_verify(vals, op, val)
            if goal_aware:  # the rev4 trap, kept only as a contrast
                ok = ok and (op, s1, s2) == task.slot_goal(sl)
            if ok:
                o.publish(); commits += 1
                units[sl].q = "resolved"; last[sl] = (op, s1, s2)
                edges.math.add((s1, sl)); edges.math.add((s2, sl))
            else:
                o.discard()
    snap = {k: v.payload for k, v in s.snapshot().items()}
    success = snap.get("out") == task.target() and _derivation_matches(task, last)
    return {"success": success, "proposals": proposals, "commits": commits, "snap": snap,
            "committed_actions": last}


def _unit_input(task, slot, msg, H):
    m = msg[:FEAT] if H >= FEAT else np.pad(msg, (0, FEAT - H))
    return np.concatenate([enc_goal(task, slot), m, [1.0]])


def unit_states(task, params, steps):
    """Deterministic activation trajectory (depends on goal and shared params only)."""
    hs = {sl: np.zeros(params.H) for sl in SLOTS}
    traj = []
    for _ in range(steps):
        hs = {sl: np.tanh(params.W_upd @ _unit_input(task, sl, hs[[x for x in SLOTS if x != sl][0]], params.H))
              for sl in SLOTS}
        traj.append(dict(hs))
    return traj


def _same(act, goal):
    if act is None:
        return False
    return act == goal or (act[0] in ("add", "mul") and act == (goal[0], goal[2], goal[1]))


def _derivation_matches(task, committed):
    """Terminal acceptance (rev5 Section 12, goal check happens only here): the last
    committed derivation of each slot is the goal expression up to commutativity.
    Value coincidence alone does not count (rev5 qualification found value-only
    acceptance admitted wrong derivations and poisoned distillation labels)."""
    return all(_same(committed.get(sl), task.slot_goal(sl)) for sl in SLOTS)


# ---- learning: search distillation -------------------------------------------
def distill(train_tasks, seed=0, epochs=800, lr=2.0, H=64, search_tries=400):
    """Collect goal-blind verified successful traces by uniform search, then fit
    the shared scorer to the actions that produced each successful binding."""
    rng = random.Random(seed)
    params = Params.init(seed, H)
    data = []  # (task, slot, action)
    for task in train_tasks:
        for _ in range(search_tries):
            r = run_episode(task, "uniform", None, rng=rng)
            if r["success"]:
                for sl, act in r["committed_actions"].items():
                    data.append((task, sl, act))  # labels from the verified trace, not the goal
                break
    data_h = [(t, sl, a, unit_states(t, params, 6)) for t, sl, a in data]
    for _ in range(epochs):
        grad = np.zeros_like(params.W_score)
        for task, slot, act, traj in data_h:
            for hs in traj:
                h = hs[slot]
                sc = ACT_ENC @ params.W_score @ h
                p = np.exp(sc - sc.max()); p /= p.sum()
                y = np.zeros(len(ACTIONS)); y[ACTIONS.index(act)] = 1
                grad += np.outer(ACT_ENC.T @ (p - y), h)
        params.W_score -= lr * grad / max(1, 6 * len(data))
    return params, len(data)
