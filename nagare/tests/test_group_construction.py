"""Exact coefficient checks and actual medium exhaustive table control."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/weighted_plasticity"))
from group_ceiling import compile_medium, neighborhood_certificate, strassen_factors


def test_all_integer_bilinear_coefficients_and_closure_bounds():
    left, right, output, _ = strassen_factors()
    assert left.shape == right.shape == output.shape == (49, 16)
    assert neighborhood_certificate()["invariant_neighborhood_inequality"]


@pytest.mark.parametrize("name", ("A5", "S5"))
@torch.no_grad()
def test_compiled_core_all_two_token_group_products(name):
    model, multiplication, coordinates, metadata = compile_medium(name)
    assert metadata["supplied_algebra"] and metadata["bilinear_products"] <= model.bilinear
    n = len(multiplication)
    a, b = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    inputs = torch.stack((a.flatten(), b.flatten()), -1)
    targets = torch.stack((a.flatten(), multiplication[b.flatten(), a.flatten()]), -1)
    assert not model.A[coordinates[:, None], coordinates[None, :]].any()
    for offset in range(0, len(inputs), 512):
        output = model.forward_seq(inputs[offset:offset + 512]).argmax(-1)
        assert torch.equal(output, targets[offset:offset + 512])
