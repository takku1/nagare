"""1.5 confirmation — FROZEN historical artifact (2026-12-08).

This test reproduces the 1.5 negative result against the frozen protocol
(5 dev seeds 0-4, 20 confirmation seeds 100-119, length-8, break 0.25).
It is NOT a permanent correctness invariant: a future learner that beats
greedy must add its own confirmation file and may supersede this one —
do not edit the frozen constants here.

Frozen means (measured 2026-12-08): learned=0.084, greedy=0.047,
static=0.823, explicit=1.723.
"""
import statistics
import unittest

from mtn.costs.measured import regret
from mtn.experiments.dispatch_select import always_explicit, greedy, static_rule, total_cost
from mtn.experiments.workload_gen import generate
from mtn.lenses.value import choose_by_value, train_value, value_to_go

FROZEN = {"learned": 0.084, "greedy": 0.047, "static": 0.823, "explicit": 1.723}
TOL = 0.01


class TestConfirmFrozenArtifact(unittest.TestCase):
    def test_frozen_means_reproduce(self):
        dev = [generate(s, length=8, break_freq=0.25) for s in range(5)]
        w = train_value(dev)
        conf = [generate(s, length=8, break_freq=0.25) for s in range(100, 120)]
        learned, gre, stat, expl = [], [], [], []
        for ops in conf:
            ov = value_to_go(ops)
            seq = choose_by_value(w, ops, depth=2)
            learned.append(regret(float(total_cost(seq, ops)), ov))
            gre.append(regret(float(greedy(ops)[0]), ov))
            stat.append(regret(float(static_rule(ops)[0]), ov))
            expl.append(regret(float(always_explicit(ops)[0]), ov))
        means = {"learned": statistics.mean(learned), "greedy": statistics.mean(gre),
                 "static": statistics.mean(stat), "explicit": statistics.mean(expl)}
        print(f"\nconfirm-frozen: {means}")
        for k, v in means.items():
            self.assertAlmostEqual(v, FROZEN[k], delta=TOL, msg=k)


if __name__ == "__main__":
    unittest.main(verbosity=2)
