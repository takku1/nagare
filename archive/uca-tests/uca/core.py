"""Sections 2, 3, 5.1-5.3, 5.5, 10: typed blocks, flags, regions, capabilities,
copy-on-write overlays and atomic publication with dependency invalidation."""
from __future__ import annotations

import copy
import enum
from dataclasses import dataclass
from typing import Any, Callable


class Flag(enum.IntFlag):
    EXACT = 1 << 0
    SPARSE = 1 << 1
    FACTORED = 1 << 2
    MODULAR = 1 << 3
    CERTIFIED = 1 << 4
    SYMBOLIC = 1 << 5
    DENSE = 1 << 6
    RESOLVED = 1 << 7


class Region(enum.Enum):
    IMMUTABLE = "immutable"
    COMMITTED = "committed"
    WORKING = "working"
    SPECULATIVE = "speculative"
    RESERVED = "reserved"
    PERSISTENT = "persistent"


class Tri(enum.Enum):
    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"


def eligible(flags: int, known: int, req_plus: int, req_minus: int) -> Tri:
    """Section 5.2 with a known-property mask so unknown is not confused with false.

    Returns FALSE as soon as any *known* bit contradicts the masks, TRUE only when
    every required bit is known, and UNKNOWN otherwise.
    """
    if (known & req_plus) & ~flags:  # a known-required bit is known false
        return Tri.FALSE
    if (known & req_minus) & flags:  # a known-forbidden bit is known true
        return Tri.FALSE
    if (req_plus | req_minus) & ~known:
        return Tri.UNKNOWN
    return Tri.TRUE


class IntegrityError(Exception):
    """Fatal integrity failure (Section 12)."""


class PermissionDenied(Exception):
    pass


class StaleVersion(Exception):
    pass


@dataclass
class Block:
    id: str
    version: int
    type: str
    payload: Any
    region: Region
    flags: int = 0
    known: int = 0
    deps: frozenset = frozenset()
    certs: frozenset = frozenset()  # certificate ids attached to this block


@dataclass(frozen=True)
class Handle:
    id: str
    version: int


@dataclass(frozen=True)
class Capability:
    op: str  # read | write | resolve | execute | promote
    region: Region


FlagFn = Callable[[Any], tuple[int, int]]


class Store:
    """Committed storage. All mutation goes through Overlay.publish()."""

    def __init__(self, flag_fn: FlagFn | None = None):
        self._blocks: dict[str, Block] = {}
        self.epoch = 0  # global snapshot version
        self.flag_fn = flag_fn or (lambda p: (0, 0))
        self.revoked_certs: set[str] = set()
        self.publish_log: list[dict] = []

    # --- reads -----------------------------------------------------------
    def get(self, h: Handle) -> Block:
        b = self._blocks.get(h.id)
        if b is None or b.version != h.version:
            raise StaleVersion(f"{h.id}@{h.version}")
        return b

    def handle(self, bid: str) -> Handle:
        return Handle(bid, self._blocks[bid].version)

    def ids(self):
        return list(self._blocks)

    def snapshot(self) -> dict[str, Block]:
        return {k: copy.copy(v) for k, v in self._blocks.items()}

    # --- bootstrap (host-only, before any episode) -----------------------
    def seed(self, bid, type_, payload, region=Region.IMMUTABLE, deps=()):
        if bid in self._blocks:
            raise IntegrityError("seed over existing id")
        f, k = self.flag_fn(payload)
        self._blocks[bid] = Block(bid, 1, type_, payload, region, f, k, frozenset(deps))

    def dependents_closure(self, roots) -> set[str]:
        """Full (not summarised) transitive dependents of roots."""
        out, frontier = set(), set(roots)
        while frontier:
            nxt = {b.id for b in self._blocks.values() if b.deps & frontier} - out
            out |= nxt
            frontier = nxt
        return out

    def overlay(self, caps: set[Capability]) -> "Overlay":
        return Overlay(self, caps)


class Overlay:
    """Isolated speculative writes (Section 5.3). Nothing is visible until publish."""

    def __init__(self, store: Store, caps: set[Capability]):
        self.store = store
        self.caps = caps
        self.base_epoch = store.epoch
        self.reads: dict[str, int] = {}
        self.writes: dict[str, Block] = {}
        self.closed = False

    def _need(self, op, region):
        if Capability(op, region) not in self.caps:
            raise PermissionDenied(f"{op} on {region.value}")

    def read(self, h: Handle):
        if h.id in self.writes:
            return self.writes[h.id].payload
        b = self.store.get(h)
        self._need("read", b.region)
        self.reads[h.id] = b.version
        return b.payload

    def write(self, bid, type_, payload, region=Region.COMMITTED, deps=(), certs=()):
        if self.closed:
            raise IntegrityError("write after close")
        existing = self.store._blocks.get(bid)
        if existing is not None:
            if existing.region is Region.IMMUTABLE:
                raise PermissionDenied("immutable region")
            self._need("write", existing.region)
            self.reads.setdefault(bid, existing.version)
        else:
            self.reads.setdefault(bid, 0)   # rev6 S24: creation conflicts on absence (version 0)
        self._need("write", region)
        ver = (existing.version + 1) if existing else 1
        self.writes[bid] = Block(bid, ver, type_, payload, region, 0, 0,
                                 frozenset(deps), frozenset(certs))
        return Handle(bid, ver)

    def discard(self):
        self.writes.clear()
        self.closed = True

    def publish(self, fault_at: int | None = None) -> set[str]:
        """Atomic publication.

        1. revalidate read versions (optimistic concurrency);
        2. compute affected dependency closure;
        3. prepare refreshed flags + certificate revocations in a staged copy;
        4. swap in one step.  `fault_at` injects a failure during preparation to
           prove no partial state escapes.
        """
        if self.closed:
            raise IntegrityError("publish after close")
        st = self.store
        for bid, v in self.reads.items():
            cur = st._blocks.get(bid)
            if (0 if cur is None else cur.version) != v:
                self.discard()
                raise StaleVersion(bid)
        staged = dict(st._blocks)
        affected = st.dependents_closure(self.writes) - set(self.writes)
        revoked = set()
        for i, (bid, nb) in enumerate(self.writes.items()):
            if fault_at is not None and i == fault_at:
                self.discard()
                raise IntegrityError("injected prepublication fault")
            nb = copy.copy(nb)
            nb.flags, nb.known = st.flag_fn(nb.payload)
            staged[bid] = nb
        for bid in affected:
            ob = copy.copy(staged[bid])
            revoked |= set(ob.certs)
            ob.certs = frozenset()
            ob.flags &= ~Flag.CERTIFIED
            ob.known &= ~Flag.CERTIFIED  # certificate status must be rechecked
            ob.version += 1
            staged[bid] = ob
        # --- single atomic swap ------------------------------------------
        st._blocks = staged
        st.revoked_certs |= revoked
        st.epoch += 1
        st.publish_log.append({"epoch": st.epoch, "writes": sorted(self.writes),
                               "invalidated": sorted(affected)})
        self.closed = True
        return affected
