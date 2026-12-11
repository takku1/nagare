"""G4: learned lens beats fixed (zero) potential on held-out targets."""
import math
import random
import unittest

from mtn.lenses.learned import gaussian_basis, train_lens, apply_lens
from mtn.measures.finite import FiniteMeasure


def make_episodes(seed, n=12):
    rng = random.Random(seed)
    eps = []
    for _ in range(n):
        states = [0.0, 1.0, 2.0]
        mu = FiniteMeasure({s: 1 / 3 for s in states}).normalised()
        feats = {s: [gaussian_basis(s, 2.0, 1.0)] for s in states}
        eps.append((mu, feats, 2.0))  # target concentrates near centre 2.0
    return eps


class TestG4Lens(unittest.TestCase):
    def test_learned_beats_zero_potential_nll(self):
        train = make_episodes(0)
        alphas = train_lens(train, lr=0.5, steps=100)
        self.assertNotEqual(alphas, [0.0])

        def mean_nll(eps, use):
            total = 0.0
            for mu, feats, target in eps:
                out = use(mu, feats)
                total += -math.log(max(out.weights.get(target, 1e-12), 1e-12))
            return total / len(eps)

        held = make_episodes(99)
        learned = mean_nll(held, lambda mu, f: apply_lens(mu, f, alphas))
        zero = mean_nll(held, lambda mu, f: apply_lens(mu, f, [0.0]))
        self.assertLess(learned, zero)


if __name__ == "__main__":
    unittest.main(verbosity=2)
