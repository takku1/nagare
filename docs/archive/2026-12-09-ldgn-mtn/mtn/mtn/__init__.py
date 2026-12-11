"""MTN 1.1 standalone reference — G0 scope only.

Explicit finite measures, validated kernels, stable tilting, E1 compact
residue transport with an independent enumerative oracle. No LDGN dependency.
Learned potential / gradients are out of scope until G0 qualifies.
"""
__version__ = "1.1.0-g0"

from mtn.measures.finite import FiniteMeasure, ZeroSupportError
from mtn.measures.residue import UniformInterval, residue_histogram

__all__ = ["FiniteMeasure", "ZeroSupportError", "UniformInterval", "residue_histogram"]
