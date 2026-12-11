"""G3: composition + E2 Gaussian + crossover measurements."""
import time
import unittest
from fractions import Fraction

from mtn.measures.gaussian import gaussian_affine_transport, gaussian_tilt_linear
from mtn.transport.composition import affine_uniform_coset, compose_residues


def brute_compose(N, m1, m2):
    counts = [0] * m2
    for x in range(N):
        counts[(x % m1) % m2] += 1
    return {j: Fraction(c, N) for j, c in enumerate(counts)}


class TestG3Composition(unittest.TestCase):
    def test_residue_composition_matches_brute_force(self):
        for N, m1, m2 in [(20, 6, 4), (50, 7, 3), (100, 24, 8)]:
            self.assertEqual(compose_residues(N, m1, m2), brute_compose(N, m1, m2))

    def test_affine_coset_shrink(self):
        # gcd(2,6)=2: uniform on Z6 -> uniform on coset of size 3 (not Z6).
        out = affine_uniform_coset(6, 2, 0)
        self.assertEqual(len(out), 3)
        self.assertEqual(sum(out.values()), Fraction(1, 1))
        # Bijective case stays uniform on full Zn.
        out2 = affine_uniform_coset(7, 3, 1)
        self.assertEqual(len(out2), 7)
        self.assertTrue(all(p == Fraction(1, 7) for p in out2.values()))

    def test_gaussian_affine_and_linear_tilt(self):
        mean, cov = (1.0, 2.0), ((1.0, 0.5), (0.5, 2.0))
        A = ((2.0, 0.0), (0.0, 1.0))
        nm, nc = gaussian_affine_transport(mean, cov, A, (0.0, 0.0))
        self.assertEqual(nm, (2.0, 2.0))
        self.assertAlmostEqual(nc[0][0], 4.0, places=12)
        self.assertAlmostEqual(nc[1][1], 2.0, places=12)
        tm, tc = gaussian_tilt_linear(mean, cov, (1.0, 0.0), temperature=1.0)
        self.assertAlmostEqual(tm[0], 2.0, places=12)  # mean += S v
        self.assertEqual(tc, cov)  # covariance preserved

    def test_crossover_descriptor_vs_enumeration(self):
        # Measured crossover: descriptor query is O(1) ints, enumeration is O(N).
        from mtn.measures.residue import UniformInterval, residue_histogram
        from mtn.transport.compact import query_residue

        N, m = 1_000_000, 24
        t0 = time.perf_counter()
        hist = residue_histogram(UniformInterval(N, m))  # O(m)
        t_compact = time.perf_counter() - t0
        self.assertEqual(sum(hist.values()), Fraction(1, 1))
        t0 = time.perf_counter()
        counts = [0] * m
        for x in range(N):  # O(N) enumeration
            counts[x % m] += 1
        t_enum = time.perf_counter() - t0
        self.assertEqual({j: Fraction(c, N) for j, c in enumerate(counts)}, hist)
        # Compact is faster on this size; record without asserting orders of magnitude.
        self.assertLess(t_compact, t_enum)


if __name__ == "__main__":
    unittest.main(verbosity=2)
