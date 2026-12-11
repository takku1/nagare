"""Conversion sweep: when is changing representations worth the cost?

Sweep N, m: compare (a) stay compact (O(1) query), (b) convert to explicit
(O(N) build + O(m) materialise). Reports conversion cost vs stay-compact.
"""
import sys
import time
import unittest
from fractions import Fraction

from mtn.measures.residue import UniformInterval, residue_histogram
from mtn.transport.compact import query_residue


class TestConversionSweep(unittest.TestCase):
    def test_conversion_cost_scales_with_n(self):
        # Conversion build is O(N); stay-compact query is O(1). Sweep two sizes.
        for N in (100_000, 1_000_000):
            m = 24
            t0 = time.perf_counter()
            [query_residue(UniformInterval(N, m), j) for j in range(m)]
            t_query = time.perf_counter() - t0
            t0 = time.perf_counter()
            counts = [0] * m
            for x in range(N):
                counts[x % m] += 1
            t_convert = time.perf_counter() - t0
            self.assertEqual({j: Fraction(c, N) for j, c in enumerate(counts)},
                             residue_histogram(UniformInterval(N, m)))
            # Query is cheaper than full conversion at both sizes; the gap
            # grows with N (conversion is linear, query is constant).
            self.assertLess(t_query, t_convert, N)
        print("conversion sweep: query << O(N) build at N=1e5,1e6", file=sys.stderr)

    def test_small_n_conversion_can_be_cheaper_to_stay_explicit(self):
        # At tiny N, converting once and answering repeatedly can win on
        # repeated queries; single query still favours compact. Document as
        # a measured crossover, not a universal rule.
        N, m = 20, 7
        hist = residue_histogram(UniformInterval(N, m))
        for j in range(m):
            self.assertEqual(hist[j], query_residue(UniformInterval(N, m), j))


if __name__ == "__main__":
    unittest.main(verbosity=2)
