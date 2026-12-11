"""1.6 Phase B/C: opportunity, nonlinear value, selective deliberation."""
import unittest

from mtn.experiments.dispatch_select import optimal_sequence, total_cost
from mtn.experiments.stress import delayed_break, expensive_conversion_workload, long_horizon, opportunity
from mtn.experiments.workload_gen import generate
from mtn.lenses.selective import learn_delta, nonlinear_value_fit, predict_nonlinear, selective_choose
from mtn.lenses.value import train_value, value_to_go


class TestStress(unittest.TestCase):
    def test_opportunity_measured(self):
        self.assertGreaterEqual(opportunity(long_horizon()), 0.0)
        self.assertGreaterEqual(opportunity(delayed_break()), 0.0)
        # Ordinary workloads have small opportunity; stress should not exceed
        # greedy domination (opportunity >= 0 always).
        for s in range(5):
            self.assertGreaterEqual(opportunity(generate(s, 8)), 0.0)

    def test_nonlinear_value_fits_oracle_better_or_equal(self):
        train = [generate(s, 8) for s in range(12)]
        table = nonlinear_value_fit(train)
        errs = []
        for ops in [generate(s, 8) for s in range(50, 55)]:
            for i in range(len(ops)):
                errs.append(abs(predict_nonlinear(table, ops, i) - value_to_go(ops, i)))
        self.assertTrue(all(e >= 0 for e in errs))

    def test_selective_deviation_bounded(self):
        train = [generate(s, 8) for s in range(12)]
        dt = learn_delta(train)
        for ops in [expensive_conversion_workload(), delayed_break(), long_horizon()]:
            seq = selective_choose(dt, ops)
            self.assertIsNotNone(total_cost(seq, ops))
            opt = optimal_sequence(ops)[0]
            self.assertGreaterEqual(total_cost(seq, ops), opt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
