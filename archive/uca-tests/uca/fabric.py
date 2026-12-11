"""UCA-Fabric v0.1 (rev6 Part II) on the UCA-Runtime (Part I).

Benchmark: out = op2(op1(in_a, in_b), in_c); obligations t0 (optional
intermediate) and out. Terminal acceptance: the committed derivation of `out`
is polynomially identical to the goal expression over symbolic inputs (exact),
so value coincidences never count. Step verification is goal-blind.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .core import Capability, Region, Store

# ---- exact polynomials over in0, in1, in2 -------------------------------------
Poly = dict  # {(e0, e1, e2): int}


def pvar(i):
    e = [0, 0, 0]; e[i] = 1
    return {tuple(e): 1}


def padd(p, q, s=1):
    r = dict(p)
    for k, v in q.items():
        r[k] = r.get(k, 0) + s * v
        if r[k] == 0:
            del r[k]
    return r


def pmul(p, q):
    r = {}
    for (a, x), (b, y) in itertools.product(p.items(), q.items()):
        k = tuple(i + j for i, j in zip(a, b))
        r[k] = r.get(k, 0) + x * y
        if r[k] == 0:
            del r[k]
    return r


OPS = {"add": lambda a, b: a + b, "mul": lambda a, b: a * b, "sub": lambda a, b: a - b}
POPS = {"add": lambda p, q: padd(p, q), "mul": pmul, "sub": lambda p, q: padd(p, q, -1)}
OPN = list(OPS)
INPUTS = ["in0", "in1", "in2"]
SRCS = INPUTS + ["t0"]
SLOTS = ["t0", "out"]
CAPS = {Capability(op, r) for op in ("read", "write") for r in Region if r is not Region.IMMUTABLE}
CAPS |= {Capability("read", Region.IMMUTABLE)}


@dataclass(frozen=True)
class Procedure:
    """A qualified library procedure p(x, y, z) = op2(op1(x, y), z)."""
    name: str
    op1: str
    op2: str

    def value(self, x, y, z):
        return OPS[self.op2](OPS[self.op1](x, y), z)

    def poly(self, px, py, pz):
        return POPS[self.op2](POPS[self.op1](px, py), pz)


@dataclass
class Task:
    inputs: tuple
    op1: str
    a: str
    b: str
    op2: str
    c: str

    def goal_poly(self):
        P = {k: pvar(i) for i, k in enumerate(INPUTS)}
        return POPS[self.op2](POPS[self.op1](P[self.a], P[self.b]), P[self.c])

    def obligation_poly(self, slot):
        """Declared obligation contracts (Section 28): t0 = op1(a, b); out = goal."""
        P = {k: pvar(i) for i, k in enumerate(INPUTS)}
        return POPS[self.op1](P[self.a], P[self.b]) if slot == "t0" else self.goal_poly()

    def target(self):
        v = dict(zip(INPUTS, self.inputs))
        return OPS[self.op2](OPS[self.op1](v[self.a], v[self.b]), v[self.c])


def sample_task(rng, combos):
    op1, op2 = rng.choice(combos)
    a, b, c = (rng.choice(INPUTS) for _ in range(3))
    return Task(tuple(rng.randint(-10**6, 10**6) for _ in range(3)), op1, a, b, op2, c)


def all_combos():
    return list(itertools.product(OPN, OPN))


# ---- observation (Section 21/22) ----------------------------------------------
OBS_W = 2 * len(OPN) + 3 * len(INPUTS) + len(SLOTS)  # masked goal one-hots + descriptor d_i


def observe(task, slot, mask):
    """mask: 'own' (each unit sees its own sub-goal), 'split' (no unit sees its own
    operation; Section 36), 'full' (union: central-controller information)."""
    v = np.zeros(OBS_W)
    o1, o2, a0 = 0, len(OPN), 2 * len(OPN)
    see = {"own": {"t0": {"op1", "a", "b"}, "out": {"op2", "c"}},
           "split": {"t0": {"a", "b", "op2"}, "out": {"c", "op1"}},
           "full": {"t0": {"op1", "op2", "a", "b", "c"}, "out": {"op1", "op2", "a", "b", "c"}}}[mask][slot]
    if "op1" in see: v[o1 + OPN.index(task.op1)] = 1
    if "op2" in see: v[o2 + OPN.index(task.op2)] = 1
    for j, k in enumerate("abc"):
        if k in see:
            v[a0 + 3 * j + INPUTS.index(getattr(task, k))] = 1
    v[a0 + 3 * len(INPUTS) + SLOTS.index(slot)] = 1   # descriptor d_i: which obligation it is bound to
    return v


# ---- generator (Section 27) ----------------------------------------------------
def generate(store_ids, slot, library):
    """Generic type-directed enumeration: primitives and library procedures over
    ready, readable, type-compatible arguments; abstain always included."""
    ready = [s for s in SRCS if s in store_ids and s != slot]
    cands = [("abstain",)]
    cands += [(op, x, y) for op in OPN for x in ready for y in ready]
    for p in library:
        cands += [(p.name, x, y, z) for x in ready for y in ready for z in ready]
    return cands


def action_vocab(library):
    names = OPN + [p.name for p in library]
    return names


def enc_action(act, names):
    v = np.zeros(1 + len(names) + 3 * len(SRCS))
    if act[0] == "abstain":
        v[0] = 1
        return v
    v[1 + names.index(act[0])] = 1
    for j, s in enumerate(act[1:]):
        v[1 + len(names) + j * len(SRCS) + SRCS.index(s)] = 1
    return v


# ---- parameters ---------------------------------------------------------------
@dataclass
class Params:
    W_upd: np.ndarray
    W_score: np.ndarray
    H: int
    names: list

    @staticmethod
    def init(seed, H=64, library=()):
        r = np.random.default_rng(seed)
        names = action_vocab(list(library))
        A = 1 + len(names) + 3 * len(SRCS)
        return Params(r.normal(size=(H, 2 * OBS_W + 1)) * 0.3, r.normal(size=(A, H)) * 0.1, H, names)


def stream(seed, step, unit, purpose):
    """Counter-based RNG stream (Section 26)."""
    return np.random.default_rng([seed, step, unit, purpose])


def _unit_input(obs, msg):
    return np.concatenate([obs, msg, [1.0]])


def activations(task, params, steps, mask, comm, shuffle_task=None):
    """Synchronous message passing over the fixed 2-unit topology (Section 21/23).
    comm: 'on' | 'off' | 'shuffle'. Empty neighbourhood (off) gives zero message."""
    hs = {sl: np.zeros(params.H) for sl in SLOTS}
    hs_sh = {sl: np.zeros(params.H) for sl in SLOTS}
    traj = []
    for _ in range(steps):
        new, new_sh = {}, {}
        for sl in SLOTS:
            other = SLOTS[1 - SLOTS.index(sl)]
            if comm == "off":
                msg = np.zeros(OBS_W)
            elif comm == "shuffle":
                msg = hs_sh[other][:OBS_W]
            else:
                msg = hs[other][:OBS_W]
            new[sl] = np.tanh(params.W_upd @ _unit_input(observe(task, sl, mask), msg))
            if comm == "shuffle":
                new_sh[sl] = np.tanh(params.W_upd @ _unit_input(observe(shuffle_task, sl, mask), hs_sh[other][:OBS_W]))
        hs = new
        if comm == "shuffle":
            hs_sh = new_sh
        traj.append(dict(hs))
    return traj


# ---- episode ------------------------------------------------------------------
@dataclass
class EpisodeResult:
    success: bool
    proposals: int
    commits: int
    stale: int
    deferred: int
    charged: int
    log: list = field(default_factory=list)
    contributing: dict = field(default_factory=dict)
    snap: dict = field(default_factory=dict)


def goal_blind_verify(read_vals, op_value, written):
    """Validity only: the written value is the operation applied to the read values."""
    return isinstance(written, int) and op_value(*read_vals) == written


def run_episode(task, policy, *, params=None, seed=0, steps=6, mask="own", comm="on",
                shuffle_task=None, library=(), budget=10**9, temperature=0.0, knockout=None,
                goal_aware=False, arbitration="fixed"):
    """policy: 'learned' | 'uniform' | 'oracle'. knockout: slot forced to abstain
    (counterfactual credit, Section 35) with all random streams unchanged."""
    library = list(library)
    lib = {p.name: p for p in library}
    s = Store()
    for i, v in enumerate(task.inputs):
        s.seed(INPUTS[i], "int", v)
    poly = {k: pvar(i) for i, k in enumerate(INPUTS)}  # runtime metadata, not fabric-visible
    act_of = {}
    if policy == "learned":
        traj = (params.traj(task, steps, mask, comm, shuffle_task) if hasattr(params, "traj")
                else activations(task, params, steps, mask, comm, shuffle_task))
    else:
        traj = None
    goal = task.goal_poly()
    proposals = commits = stale = deferred = charged = noops = 0
    log = []
    ver = {}  # slot -> versions of the args its committed binding read
    accepted = None
    for t in range(steps):
        if accepted is not None:
            break                                          # Section 12: goal reached -> terminate
        ids = set(s.ids())
        props = []
        for ui, sl in enumerate(SLOTS):
            cands = generate(ids, sl, library)
            charged += len(cands)                     # generation charged per candidate
            r = stream(seed, t, ui, 0)
            u = r.random()                            # drawn regardless of outcome (Section 26)
            if policy == "uniform":
                act = cands[int(u * len(cands))]
            elif policy == "oracle":
                act = _oracle(task, sl, cands, poly, lib)
            else:
                X = np.array([enc_action(c, params.names) for c in cands])
                sc = params.score(X, traj[t][sl]) if hasattr(params, "score") else X @ params.W_score @ traj[t][sl]
                if temperature <= 0:
                    act = cands[int(np.argmax(sc))]
                else:
                    p = np.exp((sc - sc.max()) / temperature); p /= p.sum()
                    act = cands[int(np.searchsorted(np.cumsum(p), u * p.sum()))]
            if knockout == sl:
                act = ("abstain",)
            props.append((ui, sl, act))
        # concurrent execution against one snapshot (Section 24)
        opened = []
        for ui, sl, act in props:
            if act[0] == "abstain":
                continue
            if act_of.get(sl) == act and ver.get(sl) == tuple(s.handle(x).version for x in act[1:]):
                noops += 1; log.append((t, sl, act, "noop")); continue   # Section 24 / 12 suppression
            if charged + 1 > budget:                 # aggregate budget (Section 25)
                deferred += 1; log.append((t, sl, act, "BUDGET_DEFERRED")); continue
            charged += 1; proposals += 1
            o = s.overlay(CAPS)
            args = act[1:]
            vals = [o.read(s.handle(x)) for x in args]
            fn = lib[act[0]].value if act[0] in lib else OPS[act[0]]
            val = fn(*vals)
            o.write(sl, "int", val, region=Region.WORKING, deps=tuple(args))
            opened.append((sl, act, o, vals, fn, val))
        opened = arbitrate(opened, arbitration, seed, t)
        for sl, act, o, vals, fn, val in opened:          # deterministic publish order
            ok = goal_blind_verify(vals, fn, val)
            if goal_aware:                                  # negative-control only
                ok = ok and _poly_of(act, poly, lib) == (goal if sl == "out" else None)
            if not ok:
                o.discard(); log.append((t, sl, act, "reject")); continue
            try:
                o.publish()
            except Exception:
                stale += 1; log.append((t, sl, act, "stale")); continue
            commits += 1
            poly[sl] = _poly_of(act, poly, lib)
            act_of[sl] = act
            ver[sl] = tuple(s.handle(x).version for x in act[1:])
            if sl == "t0" and act_of.get("out") and "t0" in act_of["out"][1:]:
                poly.pop("out", None); act_of.pop("out", None)   # dependent invalidated
            log.append((t, sl, act, "commit"))
        # runtime terminal check after each step (fabric never observes its result)
        if poly.get("out") == goal:
            accepted = {"out": act_of["out"]}
            if "t0" in act_of["out"][1:]:
                accepted["t0"] = act_of["t0"]
    success = accepted is not None
    contributing = accepted or {}
    snap = {k: v.payload for k, v in s.snapshot().items()}
    return EpisodeResult(success, proposals, commits, stale, deferred, charged, log, contributing, snap)


def publish_order(n, policy, seed, step):
    """rev7 arbitration policies; all deterministic given (seed, step).
    fixed: ascending unit id (control). rotate: start position advances each step.
    seeded: counter-keyed permutation per step."""
    idx = list(range(n))
    if policy == "fixed" or n <= 1:
        return idx
    if policy == "rotate":
        k = step % n
        return idx[k:] + idx[:k]
    if policy == "seeded":
        return [int(i) for i in stream(seed, step, 10**6, 7).permutation(n)]
    raise ValueError(policy)


def arbitrate(opened, policy, seed, step):
    return [opened[i] for i in publish_order(len(opened), policy, seed, step)]


def _poly_of(act, poly, lib):
    args = [poly.get(x) for x in act[1:]]
    if any(a is None for a in args):
        return None
    if act[0] in lib:
        return lib[act[0]].poly(*args)
    return POPS[act[0]](*args)


def _oracle(task, slot, cands, poly, lib):
    """Upper reference bound: picks a candidate whose result is (or leads to) the goal."""
    goal = task.goal_poly()
    P = {k: pvar(i) for i, k in enumerate(INPUTS)}
    inner = POPS[task.op1](P[task.a], P[task.b])
    for c in cands:
        if c[0] == "abstain":
            continue
        pc = _poly_of(c, poly, lib)
        if slot == "out" and pc == goal:
            return c
        if slot == "t0" and pc == inner:
            return c
    return ("abstain",)


# ---- learning: search distillation (L2) ----------------------------------------
def collect_traces(train, *, seed=0, steps=12, tries=1000, library=()):
    """Goal-blind uniform search; keeps the contributing actions of accepted
    episodes. Returns (data, episodes_spent) - search cost is training cost."""
    data, spent = [], 0
    for ti, task in enumerate(train):
        for k in range(tries):
            spent += 1
            r = run_episode(task, "uniform", seed=seed * 10**7 + ti * 10**4 + k, steps=steps, library=library)
            if r.success:
                data += [(task, sl, act) for sl, act in r.contributing.items()]
                break
    return data, spent


def fit(data, *, seed=0, H=64, epochs=800, lr=2.0, steps=6, mask="own", comm="on", library=()):
    params = Params.init(seed, H, library)
    feats = [(sl, act, [h[sl] for h in activations(task, params, steps, mask, comm)])
             for task, sl, act in data]
    full = generate(set(SRCS), "__", library)
    X = np.array([enc_action(c, params.names) for c in full])
    idx = {c: i for i, c in enumerate(full)}
    for _ in range(epochs):
        grad = np.zeros_like(params.W_score)
        for sl, act, hs in feats:
            y = np.zeros(len(full)); y[idx[act]] = 1
            for h in hs:
                sc = X @ params.W_score @ h
                p = np.exp(sc - sc.max()); p /= p.sum()
                grad += np.outer(X.T @ (p - y), h)
        params.W_score -= lr * grad / max(1, steps * len(feats))
    return params


def distill(train, *, seed=0, mask="own", comm="on", library=(), **kw):
    data, _ = collect_traces(train, seed=seed, library=library)
    return fit(data, seed=seed, mask=mask, comm=comm, library=library, **kw), len(data)


def success_rate(tasks, policy, **kw):
    return sum(run_episode(t, policy, seed=i, **kw).success for i, t in enumerate(tasks)) / len(tasks)


# ---- rev7: exhaustive depth-2 derivation enumeration (charged search) ---------
def enumerate_derivations(task, library=()):
    """All accepted (t0_action|None, out_action) pairs under the protected terminal
    contract, checked symbolically. Returns (derivations, charged_checks).
    Order follows the generator's vocabulary order, so 'first' is a generic,
    domain-agnostic convention."""
    lib = {p.name: p for p in library}
    P = {k: pvar(i) for i, k in enumerate(INPUTS)}
    goal = task.goal_poly()
    found, charged = [], 0
    for c in generate(set(INPUTS), "out", library):       # single-step derivations
        if c[0] == "abstain":
            continue
        charged += 1
        if _poly_of(c, P, lib) == goal:
            found.append((None, c))
    for t0 in generate(set(INPUTS), "t0", library):
        if t0[0] == "abstain":
            continue
        P2 = dict(P, t0=_poly_of(t0, P, lib))
        for c in generate(set(SRCS), "out", library):
            if c[0] == "abstain" or "t0" not in c[1:]:
                continue
            charged += 1
            if _poly_of(c, P2, lib) == goal:
                found.append((t0, c))
    return found, charged


def collect_enumerated(train, label="canon", seed=0, library=()):
    """label: 'random' (one accepted derivation at random; rev6-equivalent),
    'canon' (first in vocabulary order), 'set' (all accepted actions per unit)."""
    rng = np.random.default_rng(seed)
    data, charged = [], 0
    for task in train:
        ders, c = enumerate_derivations(task, library)
        charged += c
        if not ders:
            continue
        if label == "set":
            t0s = tuple(sorted({d[0] for d in ders if d[0] is not None}))
            outs = tuple(sorted({d[1] for d in ders}))
            if t0s:
                data.append((task, "t0", t0s))
            data.append((task, "out", outs))
            continue
        two = [d for d in ders if d[0] is not None] or ders
        if label == "contract":       # rev7: intermediates must satisfy their declared obligation contract
            two = [d for d in two if d[0] is not None and _poly_of(d[0], {k: pvar(i) for i, k in enumerate(INPUTS)}, {}) == task.obligation_poly("t0")] or two
        d = two[0] if label in ("canon", "contract") else two[int(rng.integers(len(two)))]
        if d[0] is not None:
            data.append((task, "t0", d[0]))
        data.append((task, "out", d[1]))
    return data, charged
