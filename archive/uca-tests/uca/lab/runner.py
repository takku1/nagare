"""Experiment runner (rev10 Section 7): one JSON row per task, resumable, memory-ceilinged.

A run is a list of (key, thunk) units. Each thunk returns a dict of measured fields.
The runner appends rows as it goes, skips keys already present, records wall time and
resident memory per row, and stops cleanly (raising MemoryCeiling) before a declared
memory ceiling is crossed. Summaries are computed elsewhere (analysis.py), from rows.
"""
from __future__ import annotations

import hashlib
import json
import time
import tracemalloc
from pathlib import Path

import psutil


class MemoryCeiling(RuntimeError):
    """Raised between tasks when resident memory exceeds the run's ceiling. Resumable."""


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 2**20


def code_hash(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(str(x) for x in paths):
        h.update(Path(p).name.encode()); h.update(Path(p).read_bytes())
    return h.hexdigest()


def done_keys(out: Path) -> set:
    if not out.exists():
        return set()
    keys = set()
    for line in out.read_text().splitlines():
        if line.strip():
            try:
                keys.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                pass          # a torn final line from an interrupted write is ignored and redone
    return keys


def run(units, out, *, mem_ceiling_mb: float, on_row=None, trace_alloc: bool = False) -> int:
    """Execute units not yet in `out`. Returns the number of rows written in this call.

    Every row gets wall_s, cpu_s (process CPU time), rss_mb and rss_delta_mb. With trace_alloc,
    it also gets peak_alloc_mb: the peak Python allocation during that task (tracemalloc), which
    is per task, unlike resident memory. Tracing slows Python code, so timings from a traced run are
    not compared with untraced ones."""
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    have = done_keys(out); n = 0
    if out.exists() and out.stat().st_size and not out.read_bytes().endswith(b"\n"):
        with out.open("a") as f:          # terminate a torn final line so the next row starts clean
            f.write("\n")
    with out.open("a") as f:
        for key, thunk in units:
            if key in have:
                continue
            if rss_mb() > mem_ceiling_mb:
                raise MemoryCeiling(f"rss {rss_mb():.0f} MB > ceiling {mem_ceiling_mb} MB before {key}")
            before = rss_mb()
            if trace_alloc:
                tracemalloc.start(); tracemalloc.reset_peak()
            t, c = time.perf_counter(), time.process_time()
            try:
                fields = thunk()
            finally:
                wall, cpu = time.perf_counter() - t, time.process_time() - c
                peak = tracemalloc.get_traced_memory()[1] / 2**20 if trace_alloc else None
                if trace_alloc:
                    tracemalloc.stop()
            row = {"key": key, **fields, "wall_s": wall, "cpu_s": cpu,
                   "rss_mb": rss_mb(), "rss_delta_mb": rss_mb() - before}
            if trace_alloc:
                row["peak_alloc_mb"] = peak
            f.write(json.dumps(row) + "\n"); f.flush()
            n += 1
            if on_row:
                on_row(row)
    return n


def load(out) -> list[dict]:
    rows = {}
    for line in Path(out).read_text().splitlines():
        if line.strip():
            try:
                r = json.loads(line); rows[r["key"]] = r
            except (json.JSONDecodeError, KeyError):
                pass
    return list(rows.values())
