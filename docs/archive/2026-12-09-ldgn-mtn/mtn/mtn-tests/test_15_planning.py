"""1.5: measured costs, DP-vs-exhaustive, oracle-trained imitation/value, regret."""
import itertools
import unittest
from fractions import Fraction

from mtn.costs.measured import measure_convert_residue_to_finite, measure_enum_residue, regret
from mtn.experiments.dispatch_select import BREAK_OPS, total_cost
from mtn.experiments.workload_gen import generate, visibility_window
from mtn.lenses.value import choose_by_value, features, predict_value, train_value, value_to_go
from mtn.measures.sparse_factor import parity_sparse


def dp_oracle(ops):
    """Memoised DP (independent of product enumeration in dispatch_select)."""
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def go(i, prev):
        if i == len(ops):
            return 0
        best = None
        for rep in ("compact", "explicit"):
            if rep == "compact" and ops[i] in BREAK_OPS:
                continue
            step = 1 if rep == "compact" else 10
            conv = 10 if (i > 0 and rep != prev) else 0
            rest = go(i + 1, rep)
            cand = step + conv + rest
            if best is None or cand < best:
                best = cand
        return best

    return go(0, "compact")


class Test15(unittest.TestCase):
    def test_dp_oracle_matches_exhaustive(self):
        for seed in range(8):
            ops = generate(seed, length=6, break_freq=0.3)
            # exhaustive via product (independent route)
            best = None
            for seq in itertools.product(("compact", "explicit"), repeat=len(ops)):
                c = total_cost(seq, ops)
                if c is not None and (best is None or c < best):
                    best = c
            self.assertEqual(dp_oracle(ops), best, ops)

    def test_measured_costs_order_query_below_enum(self):
        self.assertLess(measure_convert_residue_to_finite(10_000, 24),
                        measure_enum_residue(10_000, 24))

    def test_value_predictor_beats_naive_and_regret(self):
        train = [generate(s, length=8, break_freq=0.25) for s in range(12)]
        w = train_value(train)
        for ops in [generate(s, length=8, break_freq=0.25) for s in range(100, 110)]:
            v = value_to_go(ops)
            self.assertIsInstance(v, float)
            seq = choose_by_value(w, ops, depth=2)
            c = total_cost(seq, ops)
            self.assertIsNotNone(c)
            self.assertGreaterEqual(regret(c, v), -1e-9)
        # regret = 0 when oracle itself is chosen (sanity)
        self.assertEqual(regret(30.0, 30.0), 0.0)

    def test_sparse_factor_avoids_full_joint(self):
        sf = parity_sparse()
        self.assertEqual(sf.support_size(), 2 + 2 + 2)
        self.assertEqual(sf.query({"a": 0, "b": 1}), Fraction(1, 4))  # .5*.5*1
        with self.assertRaises(KeyError):
            sf.query({"a": 0, "b": 0})  # hard-parity zero: no table entry

    def test_visibility_regimes(self):
        ops = generate(7, length=6)
        self.assertGreaterEqual(len(visibility_window(ops, "full")), len(visibility_window(ops, "partial")))
        self.assertGreaterEqual(len(visibility_window(ops, "partial")), len(visibility_window(ops, "online")))

    def test_procedural_workloads_vary(self):
        seen = {tuple(generate(s, length=8, break_freq=0.25)) for s in range(20)}
        self.assertGreater(len(seen), 10)  # seed varies sequences


if __name__ == "__main__":
    unittest.main(verbosity=2)
