"""Fixed directed sparse graphs for the DFO standalone track (nagare-dfo spec §03, §06).

Convention: edge (i, j) means sender j -> receiver i (A_ij = 1). Edges are returned sorted by (receiver, sender)
as an (E, 2) int64 array. NumPy only, no torch, no project imports.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

STANDALONE_SEED = 314159
FACTORIAL_SEED = 314161
MAX_REJECT = 10_000


@dataclass(frozen=True)
class Graph:
    N: int
    edges: np.ndarray        # (E, 2) [receiver, sender], sorted
    rejections: int
    seed: int
    sha256: str

    @property
    def E(self) -> int:
        return len(self.edges)


def edge_hash(edges: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(edges, dtype=np.int64).tobytes()).hexdigest()


def _reach(N: int, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    adj = [[] for _ in range(N)]
    for s, d in zip(src, dst):
        adj[s].append(d)
    seen = np.zeros(N, bool)
    seen[0] = True
    stack = [0]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                stack.append(v)
    return seen


def is_strongly_connected(N: int, edges: np.ndarray) -> bool:
    """One SCC iff node 0 reaches every node along j->i and along the reversed edges."""
    recv, send = edges[:, 0], edges[:, 1]
    return bool(_reach(N, send, recv).all() and _reach(N, recv, send).all())


def scc_count(N: int, edges: np.ndarray) -> int:
    """Number of strongly connected components (iterative Kosaraju)."""
    recv, send = edges[:, 0], edges[:, 1]
    fwd = [[] for _ in range(N)]
    rev = [[] for _ in range(N)]
    for i, j in zip(recv, send):
        fwd[j].append(i)
        rev[i].append(j)
    order, seen = [], np.zeros(N, bool)
    for s in range(N):
        if seen[s]:
            continue
        stack = [(s, 0)]
        seen[s] = True
        while stack:
            u, k = stack.pop()
            if k < len(fwd[u]):
                stack.append((u, k + 1))
                v = fwd[u][k]
                if not seen[v]:
                    seen[v] = True
                    stack.append((v, 0))
            else:
                order.append(u)
    comp = -np.ones(N, int)
    c = 0
    for s in reversed(order):
        if comp[s] >= 0:
            continue
        stack = [s]
        comp[s] = c
        while stack:
            u = stack.pop()
            for v in rev[u]:
                if comp[v] < 0:
                    comp[v] = c
                    stack.append(v)
        c += 1
    return c


def _finish(N, rows, rejections, seed) -> Graph:
    e = np.array(sorted(rows), dtype=np.int64)
    return Graph(N, e, rejections, seed, edge_hash(e))


def random_graph(N: int = 64, k: int = 8, seed: int = STANDALONE_SEED, max_reject: int = MAX_REJECT) -> Graph:
    """Each receiver draws k distinct other senders uniformly; reject until one SCC (cap: max_reject)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    for rej in range(max_reject + 1):
        rows = []
        for i in range(N):
            others = np.array([j for j in range(N) if j != i])
            rows += [(i, int(j)) for j in rng.choice(others, size=k, replace=False)]
        e = np.array(rows, dtype=np.int64)
        if is_strongly_connected(N, e):
            return _finish(N, rows, rej, seed)
    raise RuntimeError(f"no strongly connected graph after {max_reject} rejections (seed {seed})")


def factorial_graph(N: int = 64, groups: int = 4, local: int = 6, cross: int = 2, seed: int = FACTORIAL_SEED,
                    max_reject: int = MAX_REJECT) -> Graph:
    """Fixed-population topology: contiguous groups; each receiver draws `local` distinct senders from the other
    members of its own group and `cross` distinct senders from the non-group nodes, without replacement."""
    rng = np.random.Generator(np.random.PCG64(seed))
    n = N // groups
    for rej in range(max_reject + 1):
        rows = []
        for i in range(N):
            g = i // n
            own = np.array([j for j in range(g * n, (g + 1) * n) if j != i])
            other = np.array([j for j in range(N) if j // n != g])
            rows += [(i, int(j)) for j in rng.choice(own, size=local, replace=False)]
            rows += [(i, int(j)) for j in rng.choice(other, size=cross, replace=False)]
        e = np.array(rows, dtype=np.int64)
        if is_strongly_connected(N, e):
            return _finish(N, rows, rej, seed)
    raise RuntimeError(f"no strongly connected factorial graph after {max_reject} rejections (seed {seed})")
