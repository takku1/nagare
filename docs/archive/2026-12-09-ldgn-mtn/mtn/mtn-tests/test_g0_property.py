"""G0: deterministic pushforward + marginalization + composition properties."""
import random
import unittest

from mtn.lenses.fixed import tilt
from mtn.measures.finite import FiniteMeasure
from mtn.transport.explicit import marginalize, pushforward, transport


class TestG0Property(unittest.TestCase):
    def test_deterministic_pushforward(self):
        mu = FiniteMeasure({0: 0.3, 1: 0.3, 2: 0.4}).normalised()
        out = pushforward(mu, lambda s: s % 2)
        self.assertAlmostEqual(out.mass(), 1.0, places=12)
        self.assertAlmostEqual(out.weights[0], 0.7, places=12)
        self.assertAlmostEqual(out.weights[1], 0.3, places=12)

    def test_marginalize_sums(self):
        mu = FiniteMeasure({("a", 1): 0.2, ("a", 2): 0.3, ("b", 1): 0.5}).normalised()
        out = marginalize(mu, [("a", 1), ("a", 2), ("b", 1)], key=lambda s: s[0])
        self.assertAlmostEqual(out.weights["a"], 0.5, places=12)
        self.assertAlmostEqual(out.mass(), 1.0, places=12)

    def test_transport_then_tilt_composition(self):
        # Mass contract at each step of the Feynman-Kac update.
        rng = random.Random(2)
        n, k = 4, 5
        w = [rng.random() for _ in range(n)]
        tot = sum(w)
        mu = FiniteMeasure({i: x / tot for i, x in enumerate(w)}).normalised()
        raw = [[rng.random() for _ in range(k)] for _ in range(n)]
        K = [[x / sum(r) for x in r] for r in raw]
        states = [f"s{i}" for i in range(k)]
        nu = transport(mu, K, states)
        self.assertAlmostEqual(nu.mass(), 1.0, places=12)
        scores = {s: rng.uniform(-1, 1) for s in states}
        mu2 = tilt(nu, scores, temperature=1.0)
        self.assertAlmostEqual(mu2.mass(), 1.0, places=12)
        self.assertEqual(mu2.support(), nu.support())  # no new support from tilt

    def test_tilt_temperature_invariance_up_to_scale(self):
        mu = FiniteMeasure({"a": 0.5, "b": 0.5}).normalised()
        a = tilt(mu, {"a": 0.0, "b": 1.0}, temperature=1.0)
        b = tilt(mu, {"a": 0.0, "b": 2.0}, temperature=2.0)
        self.assertAlmostEqual(a.weights["b"], b.weights["b"], places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
