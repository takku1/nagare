"""E3: local maps preserve independence; coupled maps break it."""
import unittest
from fractions import Fraction

from mtn.measures.factorized import FactorizedMeasure


class TestE3(unittest.TestCase):
    def test_joint_is_product_of_marginals(self):
        fm = FactorizedMeasure({
            "a": {0: Fraction(1, 3), 1: Fraction(2, 3)},
            "b": {0: Fraction(1, 2), 1: Fraction(1, 2)},
        })
        j = fm.joint()
        self.assertEqual(j[(0, 0)], Fraction(1, 6))
        self.assertEqual(sum(j.values()), Fraction(1, 1))

    def test_local_map_preserves_factorization(self):
        fm = FactorizedMeasure({
            "a": {0: Fraction(1, 2), 1: Fraction(1, 2)},
            "b": {0: Fraction(1, 3), 1: Fraction(2, 3)},
        })
        out = fm.local_pushforward("a", lambda s: s % 2)
        self.assertEqual(sum(out.joint().values()), Fraction(1, 1))
        self.assertEqual(out.marginals["b"], fm.marginals["b"])  # untouched

    def test_coupled_break_is_explicit(self):
        import mtn.measures.factorized as f
        with self.assertRaises(NotImplementedError):
            f.require_factorized_after_coupled()


if __name__ == "__main__":
    unittest.main(verbosity=2)
