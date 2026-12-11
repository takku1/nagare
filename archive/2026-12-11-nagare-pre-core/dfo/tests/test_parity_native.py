"""D0-A parity bridge: dfo/a2_ref.py (independent reimplementation) vs the native A2 in nagare/rdm/medium.py.

This is the only DFO test that touches project code; it loads medium.py by path and skips if it is absent.
Compares every state and the logits per step (FP32 atol 1e-6, rtol 1e-5), gradients, and a short seeded training replay.
"""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dfo.a2_ref import A2Ref  # noqa: E402

NATIVE = ROOT / "rdm" / "medium.py"
pytestmark = pytest.mark.skipif(not NATIVE.exists(), reason="native A2 source not present")
ATOL, RTOL = 1e-6, 1e-5


def _native():
    spec = importlib.util.spec_from_file_location("native_medium", NATIVE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pair(seed=0):
    mod = _native()
    torch.manual_seed(seed)
    nat = mod.build("A2", 22, 8, 64)
    ref = A2Ref({k: v.detach().clone() for k, v in nat.state_dict().items()})
    return mod, nat, ref


def _native_states(nat, x):
    seen = []
    nat.forward(x, hook=lambda t, s: (seen.append(s) or s, {}))
    _, final = nat(x, return_state=True)
    return seen[1:] + [final]           # hook sees the state before each step; append the final one


def test_forward_parity_every_step():
    _, nat, ref = _pair(0)
    x = torch.randint(0, 22, (8, 20), generator=torch.Generator().manual_seed(1))
    x[:, 5] = 22                                                     # an in-sequence input-free (NULL) step
    with torch.no_grad():
        ns = _native_states(nat, x)
        y_ref, rs = ref(x, return_states=True)
        y_nat = nat(x)
    assert len(ns) == len(rs) == 21
    for t, ((zn, Sn, _, _), (zr, Sr)) in enumerate(zip(ns, rs)):
        assert torch.allclose(zn, zr, atol=ATOL, rtol=RTOL), ("z", t, float((zn - zr).abs().max()))
        Sn_e = Sn[:, ref.recv, ref.send]
        assert torch.allclose(Sn_e, Sr, atol=ATOL, rtol=RTOL), ("S", t, float((Sn_e - Sr).abs().max()))
        off = Sn.clone(); off[:, ref.recv, ref.send] = 0
        assert off.abs().max() == 0                                  # native S lives on the ring edges only
    assert torch.allclose(y_nat, y_ref, atol=ATOL, rtol=RTOL)


def test_gradient_parity():
    _, nat, ref = _pair(2)
    x = torch.randint(0, 22, (4, 14), generator=torch.Generator().manual_seed(3))
    nat(x).square().sum().backward()
    ref(x).square().sum().backward()
    pairs = [("a", ref.a), ("b", ref.b), ("lam_raw", ref.lam_raw), ("eta_raw", ref.eta_raw), ("E", ref.Ew)]
    for name, p in pairs:
        gn = getattr(nat, name).grad
        assert torch.allclose(gn, p.grad, atol=1e-5, rtol=1e-4), name
    gW = nat.W.grad[ref.recv, ref.send]
    assert torch.allclose(gW, ref.W.grad, atol=1e-5, rtol=1e-4)
    off = nat.W.grad.clone(); off[ref.recv, ref.send] = 0
    assert off.abs().max() == 0                                      # off-graph W gets no gradient


def test_seeded_training_replay():
    """Ten Adam steps from identical weights and batches stay within tolerance (first divergence reported)."""
    _, nat, ref = _pair(4)
    on = torch.optim.Adam(nat.parameters(), lr=3e-3)
    orf = torch.optim.Adam(ref.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(5)
    for step in range(10):
        x = torch.randint(0, 22, (16, 12), generator=g)
        y = torch.randint(0, 8, (16,), generator=g)
        ln = torch.nn.functional.cross_entropy(nat(x), y)
        lr_ = torch.nn.functional.cross_entropy(ref(x), y)
        assert abs(ln.item() - lr_.item()) < 1e-4, ("loss", step, ln.item(), lr_.item())
        on.zero_grad(); ln.backward(); on.step()
        orf.zero_grad(); lr_.backward(); orf.step()
    assert torch.allclose(nat.W.detach()[ref.recv, ref.send], ref.W.detach(), atol=1e-4)
