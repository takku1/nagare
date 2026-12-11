"""Generalization: unseen sizes + unseen compositions still hold."""
import random
import unittest
from fractions import Fraction

from mtn.measures.residue import UniformInterval, residue_histogram
from mtn.transport.composition import compose_residues


def brute(N, m):
    counts = [0] * m
    for x in range(N):
        counts[x % m] += 1
    return {j: Fraction(c, N) for j, c in enumerate(counts)}


class TestGeneralization(unittest.TestCase):
    def test_unseen_sizes(self):
        rng = random.Random(1234)  # seed never used in tuning
        for _ in range(25):
            N = rng.randint(1, 500)
            m = rng.randint(2, 50)
            self.assertEqual(residue_histogram(UniformInterval(N, m)), brute(N, m))

    def test_unseen_compositions(self):
        rng = random.Random(4321)
        for _ in range(15):
            N = rng.randint(10, 200)
            m1 = rng.randint(2, 20)
            m2 = rng.randint(2, 10)
            counts = [0] * m2
            for x in range(N):
                counts[(x % m1) % m2] += 1
            self.assertEqual(compose_residues(N, m1, m2),
                             {j: Fraction(c, N) for j, c in enumerate(counts)})


if __name__ == "__main__":
    unittest.main(verbosity=2)
