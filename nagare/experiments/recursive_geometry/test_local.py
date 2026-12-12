"""Isolated tests; do not trigger or modify the other agent's Nagare suite."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from rdm.core import CORE_ARMS, build_core
from rdm.recursive_geometry import RecursiveNagare
from environment import episode


class MechanismTests(unittest.TestCase):
    def test_generator_restoration_and_stable_operation(self):
        data = episode(8, batch=4, rounds=4)
        torch.testing.assert_close(data["m"][:, 0], data["m"][:, 2])
        for b, stable in enumerate(data["stable"]):
            torch.testing.assert_close(data["m"][b, 0, stable], data["m"][b, 1, stable])
        self.assertGreater(float((data["m"][:, 0] - data["m"][:, 1]).norm()), .01)
        # Independently verify one affine observation without generator's einsum.
        b, phase, turn, op = 0, 1, 2, 3
        expected = data["m"][b, phase, op].numpy() @ data["x"][b, phase, turn, op].numpy() + data["offsets"][b, op].numpy()
        np.testing.assert_allclose(expected, data["y"][b, phase, turn, op].numpy(), atol=1e-6)

    def test_regime_controls_share_inputs_and_cues(self):
        changing = episode([6100, 2, 200], batch=4)
        for regime in ("fresh", "stationary"):
            other = episode([6100, 2, 200], batch=4, regime=regime)
            for key in ("x", "probe_x", "offsets"):
                torch.testing.assert_close(changing[key], other[key], atol=0, rtol=0)
            torch.testing.assert_close(changing["m"][:, 0], other["m"][:, 0], atol=0, rtol=0)
            self.assertEqual(changing["stable"], other["stable"])

    def test_zero_coupling_core_output_and_gradient_parity(self):
        torch.manual_seed(13)
        base = build_core("N5k", 12, 4, 32)
        candidate = RecursiveNagare(12, 4, 32, gamma=0, **CORE_ARMS["N5k"])
        candidate.load_state_dict(base.state_dict(), strict=False)
        tokens = torch.randint(0, 12, (3, 12))
        original, actual = base(tokens), candidate(tokens)
        torch.testing.assert_close(original, actual, atol=1e-5, rtol=1e-5)
        original.square().sum().backward(); actual.square().sum().backward()
        other = dict(candidate.named_parameters())
        for name, param in base.named_parameters():
            if param.grad is None:
                self.assertIsNone(other[name].grad)
            else:
                torch.testing.assert_close(param.grad, other[name].grad, atol=1e-4, rtol=2e-4)

    def test_frozen_query_arm_matches_live_before_snapshot(self):
        torch.manual_seed(14)
        model = RecursiveNagare(8, 2, 32, now="none").double()
        store, drive = torch.randn(2, 32, 8, dtype=torch.float64), torch.randn(2, 32, dtype=torch.float64)
        model.geometry = "G3"; live = model.query(store, drive)
        model.geometry = "G4"; before_snapshot = model.query(store, drive, query_store=None)
        torch.testing.assert_close(live, before_snapshot)
        snapshot = store.clone()
        old = model.query(store, drive, query_store=snapshot)
        torch.testing.assert_close(old, model.query(store + .1, drive, query_store=snapshot))

    def test_exact_decomposition_and_directional_derivative(self):
        torch.manual_seed(15)
        model = RecursiveNagare(8, 2, 32, now="none").double()
        store = torch.randn(2, 32, 8, dtype=torch.float64) * .2
        delta = torch.randn_like(store) * .1
        drive = torch.randn(2, 32, dtype=torch.float64)
        terms = model.decomposition(store, delta, drive)
        self.assertLess(float(terms["exact_residual"].abs().max()), 1e-12)
        _, jvp = torch.autograd.functional.jvp(lambda s: model.query(s, drive), store, delta)
        torch.testing.assert_close(jvp, terms["query_jvp"], atol=1e-12, rtol=1e-10)
        epsilon = 1e-5
        central = (model.query(store + epsilon * delta, drive) - model.query(store - epsilon * delta, drive)) / (2 * epsilon)
        torch.testing.assert_close(central, terms["query_jvp"], atol=1e-9, rtol=1e-7)
        errors = []
        for scale in (.2, .1, .05):
            t = model.decomposition(store, delta * scale, drive)
            errors.append(float((t["total"] - t["first"]).norm()))
        self.assertLess(errors[1], errors[0] * .3)
        self.assertLess(errors[2], errors[1] * .3)

    def test_query_and_state_reads_do_not_mutate(self):
        model = RecursiveNagare(8, 2, 32, now="none")
        state = model.init_state(2)
        before = [x.clone() if x is not None else None for x in state]
        model.step(state, torch.randn(2, 32), write=False, decay=False)
        for a, b in zip(state, before):
            if a is not None: torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_scramble_preserves_feedback_norm(self):
        model = RecursiveNagare(8, 2, 32, now="none").double()
        store, drive = torch.randn(2, 32, 8, dtype=torch.float64), torch.randn(2, 32, dtype=torch.float64)
        model.geometry = "G3"; live = model.query(store, drive) - drive
        model.geometry = "G5"; scramble = model.query(store, drive) - drive
        torch.testing.assert_close(live.norm(dim=-1), scramble.norm(dim=-1))

    def test_state_costs(self):
        model = RecursiveNagare(8, 2, 128, now="none")
        for arm, cost in (("G0", 1280), ("G3", 1280), ("G2", 2432), ("G4", 2304)):
            model.geometry = arm
            self.assertEqual(model.geometry_state_reals(), cost)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
