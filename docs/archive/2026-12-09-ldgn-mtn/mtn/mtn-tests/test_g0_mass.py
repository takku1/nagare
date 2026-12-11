"""G0: mass conservation, tilt, zero-support failure, loss accounting."""
import math
import random
import unittest

from mtn.kernels.reference import substochastic_deficit, validate_stochastic
from mtn.lenses.fixed import tilt
from mtn.measures.finite import FiniteMeasure, ZeroSupportError
from mtn.transport.explicit import prune, transport


class TestG0Mass(unittest.TestCase):
    def test_stochastic_transport_conserves_mass(self):
        rng = random.Random(0)
        for _ in range(50):
            n = rng.randint(2, 6)
            w = [rng.random() for _ in range(n)]
            tot = sum(w)
            mu = FiniteMeasure({i: x / tot for i, x in enumerate(w)}).normalised()
            raw = [[rng.random() for _ in range(4)] for _ in range(n)]
            K = [[x / sum(r) for x in r] for r in raw]
            validate_stochastic(K)
            nu = transport(mu, K, ["a", "b", "c", "d"][:4])
            self.assertAlmostEqual(nu.mass(), 1.0, places=12)

    def test_substochastic_deficit_is_accounted(self):
        K = [[0.5, 0.25], [0.1, 0.1]]  # rows sum to 0.75 / 0.2
        d = substochastic_deficit(K)
        self.assertAlmostEqual(d[0], 0.25, places=12)
        self.assertAlmostEqual(d[1], 0.8, places=12)
        mu = FiniteMeasure({"x": 1.0}).normalised()
        nu = transport(mu, [K[0]], ["a", "b"])
        self.assertAlmostEqual(nu.mass(), 0.75, places=12)
        self.assertAlmostEqual(1.0 - nu.mass(), 0.25, places=12)  # cemetery

    def test_tilt_normalises_and_zero_stays_zero(self):
        mu = FiniteMeasure({"a": 0.5, "b": 0.5}).normalised()
        out = tilt(mu, {"a": 0.0, "b": 2.0}, temperature=1.0)
        self.assertAlmostEqual(out.mass(), 1.0, places=12)
        self.assertGreater(out.weights["b"], out.weights["a"])
        # zero mass remains zero under finite tilting
        mu2 = FiniteMeasure({"a": 1.0, "b": 0.0})
        out2 = tilt(mu2, {"a": 0.0, "b": 5.0})
        self.assertEqual(out2.weights.get("b", 0.0), 0.0)

    def test_zero_support_is_explicit_failure(self):
        with self.assertRaises(ZeroSupportError):
            FiniteMeasure({}).normalised()
        with self.assertRaises(ZeroSupportError):
            tilt(FiniteMeasure({}), {}, 1.0)

    def test_prune_reports_delta(self):
        mu = FiniteMeasure({"a": 0.4, "b": 0.4, "c": 0.2}).normalised()
        kept, delta = prune(mu, {"a", "b"})
        self.assertAlmostEqual(delta, 0.2, places=12)
        self.assertAlmostEqual(kept.mass(), 0.8, places=12)

    def test_non_stochastic_rejected(self):
        with self.assertRaises(ValueError):
            validate_stochastic([[0.5, 0.25]])
        with self.assertRaises(ValueError):
            validate_stochastic([[-0.1, 1.1]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
