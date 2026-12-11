"""G5: adaptive dispatch matches oracle outputs and beats always-explicit."""
import unittest

from mtn.transport.dispatch import adaptive_dispatch, fixed_dispatch, run_dispatch


class TestG5Dispatch(unittest.TestCase):
    def test_adaptive_matches_oracle_outputs(self):
        for N, m in [(10, 3), (5000, 7), (100000, 24)]:
            self.assertEqual(run_dispatch("adaptive", N, m),
                             run_dispatch("oracle", N, m))
            mode, _ = run_dispatch("adaptive", N, m)
            self.assertEqual(mode in ("compact", "explicit"), True)

    def test_adaptive_uses_compact_where_fixed_cannot(self):
        mode_f, _ = run_dispatch("fixed", 100000, 24)
        mode_a, _ = run_dispatch("adaptive", 100000, 24)
        self.assertEqual(mode_f, "explicit")
        self.assertEqual(mode_a, "compact")
        self.assertEqual(adaptive_dispatch(10, 3), "explicit")  # small N
        self.assertEqual(fixed_dispatch(100000, 24), "explicit")


if __name__ == "__main__":
    unittest.main(verbosity=2)
