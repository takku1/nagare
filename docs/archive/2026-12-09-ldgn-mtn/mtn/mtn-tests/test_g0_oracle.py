"""G0/E1: compact residue transport vs independent enumerative oracle."""
import random
import unittest
from fractions import Fraction

from mtn.measures.residue import UniformInterval, residue_histogram
from mtn.transport.compact import compact_residue, query_residue
from mtn.transport.registry import supported


def brute_force_histogram(N: int, m: int) -> dict[int, Fraction]:
    counts = [0] * m
    for x in range(N):
        counts[x % m] += 1
    return {j: Fraction(c, N) for j, c in enumerate(counts)}


class TestG0Oracle(unittest.TestCase):
    def test_small_n_matches_brute_force_oracle(self):
        # Independent oracle == brute force. This is the ONLY oracle coverage.
        for N, m in [(1, 2), (7, 4), (10, 3), (50, 7), (100, 24), (97, 5)]:
            self.assertEqual(residue_histogram(UniformInterval(N, m)),
                             brute_force_histogram(N, m), (N, m))

    def test_large_n_algebraic_identities_not_oracle(self):
        # Large N: closed-form identities only (sums to 1, q/r counts).
        # NOT exhaustive oracle validation — brute force is infeasible.
        for N, m in [(100003, 7), (1000000, 24)]:
            h = residue_histogram(UniformInterval(N, m))
            self.assertEqual(sum(h.values()), Fraction(1, 1), (N, m))
            q, r = divmod(N, m)
            for j, p in h.items():
                self.assertEqual(p, Fraction(q + (1 if j < r else 0), N))
            # O(1) query agrees with materialisation
            for j in (0, m // 2, m - 1):
                self.assertEqual(query_residue(UniformInterval(N, m), j), h[j])

    def test_compact_agrees_with_materialise_and_registry(self):
        iv = UniformInterval(1000, 9)
        self.assertEqual(compact_residue(iv), residue_histogram(iv))
        entry = supported("uniform_interval", "mod", {"N": 1000, "m": 9})
        self.assertTrue(entry["exact"])
        self.assertEqual(entry["materialise"](), residue_histogram(iv))
        self.assertEqual(entry["query"](3), residue_histogram(iv)[3])
        with self.assertRaises(NotImplementedError):
            supported("uniform_interval", "sqrt", {"N": 10, "m": 3})

    def test_random_small_n_randomised_oracle(self):
        rng = random.Random(1)
        for _ in range(40):
            N = rng.randint(1, 200)
            m = rng.randint(2, 30)
            self.assertEqual(residue_histogram(UniformInterval(N, m)),
                             brute_force_histogram(N, m), (N, m))


if __name__ == "__main__":
    unittest.main(verbosity=2)
