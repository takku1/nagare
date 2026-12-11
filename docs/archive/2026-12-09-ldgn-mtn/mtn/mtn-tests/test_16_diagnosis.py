"""1.6 Phase A: per-workload export + paired stats + aliasing."""
import json
import unittest

from mtn.experiments.diagnose import feature_aliasing, paired_mean_ci, per_workload_rows, quantile


class TestDiagnosis(unittest.TestCase):
    def test_export_and_stats(self):
        _, rows = per_workload_rows(range(100, 120))
        self.assertEqual(len(rows), 20)
        rg = [r["regret_greedy"] for r in rows]
        rl = [r["regret_learned"] for r in rows]
        m, half = paired_mean_ci([a - b for a, b in zip(rl, rg)])
        self.assertGreaterEqual(m, 0.0)  # learned worse (historical, frozen protocol)
        self.assertGreaterEqual(quantile(rl, 0.9), quantile(rl, 0.5))
        self.assertGreaterEqual(max(rl), 0.0)
        self.assertIn("ops", rows[0])

    def test_feature_aliasing_measured(self):
        from mtn.experiments.workload_gen import generate
        ops_list = [generate(s, length=8) for s in range(30)]
        # Aliasing number is reported (not asserted to zero): features may alias.
        n = feature_aliasing(ops_list)
        self.assertGreaterEqual(n, 0)

    def test_export_is_json_serialisable(self):
        _, rows = per_workload_rows(range(100, 103))
        json.dumps(rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
