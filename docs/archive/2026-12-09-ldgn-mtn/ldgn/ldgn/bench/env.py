"""Deterministic low-contention thread environment for bench workers.

Numpy/OpenBLAS/MKL fan out threads per process; with 10+ workers on 32 cores
that oversubscribes and slows everything 2-3x. One thread per worker process
(torch already sets this in jobs; this covers the numpy side).
"""

from __future__ import annotations

import os


def configure_threads() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
