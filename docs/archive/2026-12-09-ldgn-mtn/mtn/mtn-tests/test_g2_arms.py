"""G2: matched arms produce valid measures; B vs C isolates aggregation."""
import unittest

from mtn.experiments.aggregation import run_arm


class TestG2Arms(unittest.TestCase):
    PATHS = [(0, 0.3), (0, 0.3), (1, 0.4)]  # two paths to 0, one to 1

    def test_all_arms_normalise(self):
        for arm in ("A", "B", "C"):
            self.assertAlmostEqual(run_arm(arm, self.PATHS).mass(), 1.0, places=12)

    def test_b_vs_c_isolates_aggregation(self):
        b = run_arm("B", self.PATHS)
        c = run_arm("C", self.PATHS)
        self.assertAlmostEqual(b.weights[0], 0.3 / 0.7, places=12)  # MAX
        self.assertAlmostEqual(c.weights[0], 0.6, places=12)  # SUM
        self.assertNotEqual(round(b.weights[0], 3), round(c.weights[0], 3))

    def test_fixed_potential_control(self):
        out = run_arm("C'", self.PATHS, scores={0: 0.0, 1: 0.0})
        self.assertAlmostEqual(out.mass(), 1.0, places=12)
        self.assertAlmostEqual(out.weights[0], 0.6, places=12)  # zero potential == C


if __name__ == "__main__":
    unittest.main(verbosity=2)
