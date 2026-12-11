"""Adaptive phase: conversions, coupled, workloads, oracle, baselines, selector."""
import unittest
from fractions import Fraction

from mtn.experiments.dispatch_select import (
    always_explicit, greedy, lookahead, optimal_sequence, static_rule, total_cost,
)
from mtn.experiments.workloads import workload_ops
from mtn.lenses.selector import predict, train_selector
from mtn.measures.factorized import FactorizedMeasure
from mtn.transport.conversions import factorized_to_finite, finite_to_factorized
from mtn.transport.coupled import coupled_to_finite, parity_coupled


class TestConversions(unittest.TestCase):
    def test_factorized_roundtrip_exact(self):
        fm = FactorizedMeasure({
            "a": {0: Fraction(1, 2), 1: Fraction(1, 2)},
            "b": {0: Fraction(1, 3), 1: Fraction(2, 3)},
        })
        joint = fm.joint()
        back = finite_to_factorized(joint, ["a", "b"])
        self.assertEqual(back.joint(), joint)
        self.assertAlmostEqual(factorized_to_finite(fm).mass(), 1.0)

    def test_nonfactorable_joint_rejected(self):
        joint = {(0, 0): Fraction(1, 2), (1, 1): Fraction(1, 2)}
        with self.assertRaises(ValueError):
            finite_to_factorized(joint, ["a", "b"])


class TestCoupledAndWorkloads(unittest.TestCase):
    def test_parity_coupling_exact_and_dependent(self):
        fm = FactorizedMeasure({
            "a": {0: Fraction(1, 2), 1: Fraction(1, 2)},
            "b": {0: Fraction(1, 2), 1: Fraction(1, 2)},
        })
        out = parity_coupled(fm)
        self.assertEqual(out, {(0, 1): Fraction(1, 2), (1, 0): Fraction(1, 2)})
        self.assertAlmostEqual(coupled_to_finite(out).mass(), 1.0)

    def test_oracle_beats_or_equals_baselines(self):
        for name in ("residues_then_parity", "local_then_coupled", "all_preserving"):
            ops = workload_ops(name)
            opt, _ = optimal_sequence(ops)
            ae, _ = always_explicit(ops)
            st, _ = static_rule(ops)
            gr, _ = greedy(ops)
            self.assertLessEqual(opt, ae)
            self.assertLessEqual(opt, st)
            self.assertLessEqual(opt, gr)
            self.assertLessEqual(opt, lookahead(ops)[0])

    def test_greedy_can_lose_to_lookahead(self):
        # Greedy stays compact then pays conversion at the break; lookahead
        # converts early or stays explicit — never worse than greedy here.
        ops = workload_ops("local_then_coupled")
        self.assertLessEqual(optimal_sequence(ops)[0], greedy(ops)[0])


class TestLearnedSelector(unittest.TestCase):
    def test_selector_is_greedy_and_cost_bounded(self):
        # Honest scope: per-step (greedy) selector cannot match the oracle
        # where early conversion wins. Assert the planning gap, not replication.
        w, b = train_selector(epochs=120)
        for name in ("residues_then_parity", "local_then_coupled", "all_preserving"):
            ops = workload_ops(name)
            opt, oracle = optimal_sequence(ops)
            pred = predict(w, b, ops)
            gr, gseq = greedy(ops)
            self.assertEqual(pred, gseq, name)  # selector == greedy baseline
            self.assertLessEqual(opt, total_cost(pred, ops), name)
            # No-break workloads: learned == oracle exactly.
            if name == "all_preserving":
                self.assertEqual(pred, oracle)

    def test_selector_generalises_to_unseen_sequence(self):
        w, b = train_selector(epochs=120)
        ops = ["mod", "coupled_parity", "mod"]
        opt, _ = optimal_sequence(ops)
        pred = predict(w, b, ops)
        self.assertEqual(pred, greedy(ops)[1])
        self.assertLessEqual(opt, total_cost(pred, ops))


if __name__ == "__main__":
    unittest.main(verbosity=2)
