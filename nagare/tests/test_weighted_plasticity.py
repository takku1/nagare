"""Independent batch solves and counterexamples to the old RLS interpretation."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rdm.core import Nagare
from rdm.baselines import GDNLayer
from rdm.weighted_plasticity import WeightedNagare, weighted_rls


def test_weighted_stream_matches_independent_batch_normal_equations():
    torch.manual_seed(91)
    dtype = torch.float64
    keys, targets = torch.randn(13, 5, dtype=dtype), torch.randn(13, dtype=dtype)
    weights = torch.tensor([0, .1, 1, 0, .7, .01, 1, .3, 0, 1, 1, .4, .9], dtype=dtype)
    mean, covariance = torch.zeros(5, dtype=dtype), torch.eye(5, dtype=dtype) / .01
    for key, target, weight in zip(keys, targets, weights):
        mean, covariance = weighted_rls(mean, covariance, key, target, weight)
    precision = .01 * torch.eye(5, dtype=dtype) + keys.T @ (weights[:, None] * keys)
    expected = torch.linalg.solve(precision, keys.T @ (weights * targets))
    torch.testing.assert_close(mean, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(covariance, torch.linalg.inv(precision), atol=1e-10, rtol=1e-10)


def test_rejected_observations_do_not_consume_confidence():
    mean, covariance, key = torch.zeros(3), torch.eye(3) * 100, torch.tensor([1., 0., 0.])
    for _ in range(100):
        mean, covariance = weighted_rls(mean, covariance, key, torch.tensor(9.), torch.tensor(0.))
    torch.testing.assert_close(covariance, torch.eye(3) * 100, atol=0, rtol=0)
    mean, _ = weighted_rls(mean, covariance, key, torch.tensor(1.), torch.tensor(1.))
    assert mean[0] > .99
    # Old N8 consumes the key's precision even with the memory write disabled.
    old_covariance = torch.eye(3) * 100
    for _ in range(100):
        pk = old_covariance @ key
        old_covariance -= torch.outer(pk, pk) / (1 + key @ pk)
    old_gain = (old_covariance @ key) / (1 + key @ old_covariance @ key)
    assert old_gain[0] < .01


def test_actual_rejected_writes_preserve_next_learning_opportunity():
    torch.manual_seed(93)
    candidate = WeightedNagare(16, 16, 16, now="none", dyn="eta")
    reference = Nagare(16, 16, 16, now="none", dyn="eta", key="input", rls=True)
    reference.load_state_dict(candidate.state_dict())
    previous = torch.zeros(1, 16)
    source = candidate.nb[0, 0]
    previous[0, source] = 1
    for model in (candidate, reference):
        with torch.no_grad():
            model.dw_eb.fill_(-1000)  # exact zero weight in float32
        state = model.init_state(1)
        for _ in range(100):
            state = model.step((state[0], state[1], previous, state[3]), torch.zeros(1, 16), decay=False)
        with torch.no_grad():
            model.dw_eb.fill_(1000)
        target = torch.zeros(1, 16)
        target[0, 0] = 1
        result = model.step((state[0], state[1], previous, state[3]), target, decay=False)
        if model is candidate:
            assert result[1][0, 0, 0] > .99
        else:
            assert result[1][0, 0, 0] < .01


def test_retained_prior_minimizer_and_zero_key():
    mean = torch.tensor([.3, -.8], dtype=torch.float64)
    prior = torch.tensor([[2., .2], [.2, 1.]], dtype=torch.float64)
    key, target, weight = torch.tensor([1., 2.], dtype=torch.float64), torch.tensor(3.), torch.tensor(.6)
    result, posterior = weighted_rls(.7 * mean, prior, key, target, weight)
    precision = torch.linalg.inv(prior)
    expected = torch.linalg.solve(precision + weight * torch.outer(key, key),
                                  precision @ (.7 * mean) + weight * key * target)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(torch.linalg.eigvalsh(posterior).min() > 0, torch.tensor(True))
    result, posterior = weighted_rls(mean, prior, torch.zeros_like(key), target, weight)
    torch.testing.assert_close(result, mean, atol=0, rtol=0)
    torch.testing.assert_close(posterior, prior, atol=0, rtol=0)


def test_actual_model_step_matches_batch_solve_after_retention():
    torch.manual_seed(12)
    model = WeightedNagare(20, 20, 16, now="none", dyn=True).double()
    z, store, _, _ = model.init_state(2)
    z, store = z.double(), torch.randn_like(store, dtype=torch.float64)
    previous, drive = torch.randn(2, 16, dtype=torch.float64), torch.randn(2, 16, dtype=torch.float64)
    covariance = torch.eye(8, dtype=torch.float64).expand(2, 16, 8, 8) * 3
    result = model.step((z, store, previous, covariance), drive)
    retained = torch.sigmoid(model.lam_raw)[None, :, None] * store
    weight = torch.sigmoid(model.dw_eb)
    for b, i in ((0, 0), (1, 7)):
        key = previous[b, model.nb[i]]
        precision = torch.linalg.inv(covariance[b, i])
        expected = torch.linalg.solve(precision + weight * torch.outer(key, key),
            precision @ retained[b, i] + weight * key * drive[b, i])
        torch.testing.assert_close(result[1][b, i], expected)


def test_read_only_activity_parity_and_finite_training_gradients():
    torch.manual_seed(17)
    model = WeightedNagare(24, 24, 16, dyn=True, recommit="symbol")
    reference = Nagare(24, 24, 16, dyn=True, recommit="symbol", key="input", rls=True)
    reference.load_state_dict(model.state_dict())
    state, drive = model.init_state(2), torch.randn(2, 16)
    actual, expected = model.step(state, drive), reference.step(state, drive)
    torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
    logits = model.forward_seq(torch.randint(0, 24, (2, 10)))
    logits.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_disabled_corrections_reproduce_actual_n8_trajectory():
    torch.manual_seed(33)
    candidate = WeightedNagare(24, 24, 16, dyn=True, recommit="symbol",
                               weight_confidence=False, residual_after_retention=False).double()
    reference = Nagare(24, 24, 16, dyn=True, recommit="symbol", key="input", rls=True).double()
    reference.load_state_dict(candidate.state_dict())
    actual = tuple(v.double() if v is not None else v for v in candidate.init_state(2))
    expected = tuple(v.double() if v is not None else v for v in reference.init_state(2))
    covariance = torch.eye(8, dtype=torch.float64).expand(2, 16, 8, 8) / .01
    actual = (*actual[:3], covariance)
    expected = (*expected[:3], covariance.clone())
    for drive in torch.randn(12, 2, 16, dtype=torch.float64):
        actual, expected = candidate.step(actual, drive), reference.step(expected, drive)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def test_gdn_factored_transition_forward_and_gradient_equivalence():
    torch.manual_seed(81)
    old = GDNLayer(12, 8, retention_init=.999).double()
    fast = GDNLayer(12, 8, retention_init=.999, rank_one=True).double()
    fast.load_state_dict(old.state_dict())
    x = torch.randn(3, 17, 12, dtype=torch.float64, requires_grad=True)
    copy = x.detach().clone().requires_grad_()
    old_out, old_state = old(x)
    new_out, new_state = fast(copy)
    torch.testing.assert_close(new_out, old_out, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(new_state, old_state, atol=1e-11, rtol=1e-11)
    old_out.square().sum().backward()
    new_out.square().sum().backward()
    torch.testing.assert_close(copy.grad, x.grad, atol=1e-10, rtol=1e-10)
    for a, b in zip(old.parameters(), fast.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-10, rtol=1e-10)
    ab = torch.sigmoid(fast.ab(x.detach()))
    torch.testing.assert_close(ab[..., 0], torch.full_like(ab[..., 0], .999), atol=1e-7, rtol=0)
