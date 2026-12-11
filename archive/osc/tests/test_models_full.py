"""Full-study readouts G (complex DFT) and H (edge products): same dynamics as the smoke models, the
readout keeps phase where it claims to, parameter matching holds."""
import json
import math
from pathlib import Path

import pytest
import torch

from osc import models as M
from osc import models_full as MF
from osc import tasks as T

CFG = json.loads((Path(__file__).resolve().parents[1] / "experiments" / "preregistration_smoke.json").read_text())


@pytest.mark.parametrize("kind", ["G", "H"])
def test_shapes(kind):
    m = MF.build(kind, T.VOCAB, T.OUT, 16, CFG)
    assert m(torch.randint(0, T.VOCAB, (3, 9))).shape == (3, T.OUT)


def test_rollout_matches_smoke_dynamics():
    torch.manual_seed(0)
    full = MF.build("G", T.VOCAB, T.OUT, 12, CFG)
    smoke = M.build("C", T.VOCAB, T.OUT, 12, CFG)
    sd = {k: v for k, v in full.state_dict().items() if not k.startswith("out.")}
    smoke.load_state_dict({**smoke.state_dict(), **sd})
    x = torch.randint(0, T.VOCAB, (4, 11))
    re, im, _, _ = full.rollout(x)
    with torch.no_grad():
        smoke.out.weight.copy_(torch.eye(T.OUT, 24)); smoke.out.bias.zero_()
    # the smoke model's activation readout of [re, im] through an identity-like layer
    expect = torch.cat([re, im], -1)[:, :T.OUT]
    assert torch.allclose(smoke(x), expect, atol=1e-5)


def test_edge_products_are_amplitude_weighted_relative_phase():
    m = MF.build("H", T.VOCAB, T.OUT, 10, CFG)
    re, im = torch.randn(2, 10), torch.randn(2, 10)
    idx = m.edges()
    z = torch.complex(re, im)
    q = z[:, :, None] * torch.conj(z[:, idx])
    ri, ii, rj, ij = re[:, :, None], im[:, :, None], re[:, idx], im[:, idx]
    assert torch.allclose(q.real, ri * rj + ii * ij, atol=1e-5)
    assert torch.allclose(q.imag, ii * rj - ri * ij, atol=1e-5)


def test_edge_products_invariant_to_global_phase_and_sensitive_to_relative_phase():
    """Q_ij depends on phi_i - phi_j only: a common rotation leaves it unchanged, a per-unit one does not."""
    re, im = torch.randn(1, 6), torch.randn(1, 6)
    z = torch.complex(re, im)
    rot = torch.exp(torch.tensor(1j * 0.7))
    Q = lambda w: w[:, :, None] * torch.conj(w[:, None, :])
    assert torch.allclose(Q(z * rot), Q(z), atol=1e-5)
    per = torch.exp(1j * torch.rand(1, 6) * 2 * math.pi)
    assert not torch.allclose(Q(z * per), Q(z), atol=1e-3)


def test_complex_dft_separates_signals_magnitudes_cannot():
    """Two signals with equal frequency and amplitude but different phase: same |DFT|, different DFT."""
    t = torch.arange(8, dtype=torch.float32)
    a = torch.exp(1j * (2 * math.pi * t / 8))
    b = torch.exp(1j * (2 * math.pi * t / 8 + 1.0))
    fa, fb = torch.fft.fft(a), torch.fft.fft(b)
    assert torch.allclose(fa.abs(), fb.abs(), atol=1e-4)
    assert not torch.allclose(fa, fb, atol=1e-3)


@pytest.mark.parametrize("kind", ["G", "H"])
def test_parameter_matching(kind):
    target = M.n_params(M.build("C", T.VOCAB, T.OUT, CFG["oscillator"]["units"], CFG))
    _, n = MF.matched_size(kind, T.VOCAB, T.OUT, target, CFG)
    assert abs(n - target) / target <= CFG["param_match_tolerance"]


def test_rotation_control_has_zero_frozen_frequency():
    m = MF.build("R", T.VOCAB, T.OUT, 10, CFG)
    assert float(m.omega.abs().max()) == 0 and not m.omega.requires_grad


def test_global_rotation_keeps_relative_phase_and_reset_zeroes_state():
    torch.manual_seed(3)
    m = MF.build("Cf", T.VOCAB, T.OUT, 10, CFG)
    x = torch.randint(0, T.VOCAB, (5, 6))
    re0, im0, _, _ = m.rollout(x, intervene="global", at=5)       # rotation after the last input
    re1, im1, _, _ = m.rollout(x)
    Q = lambda r, i: torch.complex(r, i)[:, :, None] * torch.conj(torch.complex(r, i)[:, None, :])
    assert torch.allclose(Q(re0, im0), Q(re1, im1), atol=1e-4)
    assert not torch.allclose(re0, re1, atol=1e-4)
    re2, im2, _, _ = m.rollout(x, intervene="reset", at=5)
    assert float(re2.abs().max()) == 0 and float(im2.abs().max()) == 0


def test_rewire_preserves_coupling_values():
    m = MF.build("Cf", T.VOCAB, T.OUT, 10, CFG)
    r = MF.rewire(m)
    assert torch.allclose(m.C_re.flatten().sort().values, r.C_re.flatten().sort().values)
    assert not torch.allclose(m.C_re, r.C_re)


def test_diagnostics_detect_synchrony():
    re = torch.ones(50, 8); im = torch.zeros(50, 8)                # every unit identical: full synchrony
    assert MF.diagnostics(re, im)["coherence"] > 0.99
    g = torch.Generator().manual_seed(0)
    re, im = torch.randn(50, 8, generator=g), torch.randn(50, 8, generator=g)
    d = MF.diagnostics(re, im)
    assert d["coherence"] < 0.6 and d["eff_dim"] > 8
