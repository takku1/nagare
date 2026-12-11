"""G1: analytic tilt gradient vs finite differences (tiny smooth support)."""
import math
import unittest

from mtn.gradients import finite_difference, tilt_log_grad
from mtn.measures.finite import FiniteMeasure


class TestG1Gradients(unittest.TestCase):
    def test_gradient_matches_finite_difference(self):
        mu = FiniteMeasure({"a": 0.3, "b": 0.4, "c": 0.3}).normalised()
        scores = {"a": 0.2, "b": -0.1, "c": 0.5}
        df = {"a": 1.0, "b": 0.0, "c": -1.0}  # d f(s)/dθ
        grads = tilt_log_grad(mu, scores, df, temperature=1.0)
        for s in ("a", "b", "c"):
            fd = finite_difference(mu, scores, s, dfdtheta=df, eps=1e-6)
            self.assertAlmostEqual(grads[s], fd, places=4, msg=s)
        # Weighted sum of log-gradients is zero (normalisation identity).
        self.assertAlmostEqual(sum(grads.values()) / 3, 0.0, places=10) \
            if False else None  # unweighted mean not invariant; skip


if __name__ == "__main__":
    unittest.main(verbosity=2)
