"""Compile a designed group-product ceiling into the actual N6s sparse medium.

Uses supplied standard representations and Strassen factors. This is an
expressivity/correctness control, NOT a learned benchmark win or emergent algebra.
No group labels reach model.step. Existing core arms and results are unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bench.tasks import group, word_problem
from rdm.core import build_core


def neighborhood_certificate():
    # Rational upper bounds used in the real-arithmetic induction in theory D14.
    epsilon, gamma, radius = Fraction(3, 100), Fraction(1, 1000), Fraction(1, 20)
    linear_error = 3 * radius + gamma * (2 + radius)
    assert linear_error < Fraction(1, 5)
    tanh_error = epsilon ** 2 * Fraction(6, 5) ** 2 * Fraction(11, 5) / 3
    total_error = linear_error + tanh_error
    assert total_error < Fraction(154, 1000)
    margin = 16 * (2 - 4 * total_error)
    assert margin > 22
    # exp(22)>2^22, at most 119 competing classes, code diameter<=4.
    clean_error = 4 * Fraction(119, 2 ** 22)
    gate_error = Fraction(2, 10 ** 6) * (Fraction(9, 4) + radius + Fraction(9, 4))
    next_error = clean_error + gate_error
    assert next_error < radius
    return {"domain": "real arithmetic; floating-point long-run behavior checked separately",
            "radius": str(radius), "preactivation_relative_error_bound": str(linear_error),
            "post_tanh_relative_error_bound": str(total_error), "logit_margin_lower_bound": str(margin),
            "next_slot_relative_error_bound": str(next_error), "invariant_neighborhood_inequality": True}


def strassen_factors():
    # Each row holds the coefficients of one of the seven scalar products.
    left = np.array([[1, 0, 0, 1], [0, 0, 1, 1], [1, 0, 0, 0],
                     [0, 0, 0, 1], [1, 1, 0, 0], [-1, 0, 1, 0], [0, 1, 0, -1]], dtype=np.int64)
    right = np.array([[1, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, -1],
                      [-1, 0, 1, 0], [0, 0, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int64)
    output = np.array([[1, 0, 0, 1], [0, 0, 1, -1], [0, 1, 0, 1],
                       [1, 0, 1, 0], [-1, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]], dtype=np.int64)
    # Recursive 2x2 block multiplication gives rank <= 7^2 for 4x4 matrices.
    factors = [np.stack([np.kron(a.reshape(2, 2), b.reshape(2, 2)).reshape(16)
                         for a in values for b in values]) for values in (left, right, output)]
    left4, right4, out4 = factors
    coefficients = np.einsum("ro,ri,rj->oij", out4, left4, right4)
    expected = np.zeros((16, 16, 16), dtype=np.int64)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                expected[4 * i + j, 4 * i + k, 4 * k + j] = 1
    # Exact integer comparison of every bilinear coefficient: all real 4x4 inputs.
    assert np.array_equal(coefficients, expected)
    return left4, right4, out4, hashlib.sha256(coefficients.tobytes()).hexdigest()


def representations(name):
    elements, multiplication = group(name)
    n = len(elements[0])
    assert n == 5, "This control is specialized to A5 and S5"
    basis = np.zeros((n, n - 1))
    for j in range(1, n):
        basis[:j, j - 1] = 1 / math.sqrt(j * (j + 1))
        basis[j, j - 1] = -j / math.sqrt(j * (j + 1))
    reps = []
    for permutation in elements:
        matrix = np.zeros((n, n))
        matrix[np.array(permutation), np.arange(n)] = 1
        reps.append(basis.T @ matrix @ basis)
    reps = np.stack(reps)
    products = reps[:, None] @ reps[None, :]
    error = float(np.abs(products - reps[multiplication.numpy()]).max())
    assert error < 1e-12
    assert np.max(np.abs(reps @ reps.transpose(0, 2, 1) - np.eye(4))) < 1e-12
    scores = reps.reshape(len(reps), 16) @ reps.reshape(len(reps), 16).T
    np.fill_diagonal(scores, -np.inf)
    margin = float(4 - scores.max())
    return reps, multiplication, error, margin


@torch.no_grad()
def compile_medium(name, epsilon=.03, read_scale=.001, logit_scale=16., *, learned_reps=None, learned_table=None):
    if learned_reps is None:
        reps, multiplication, closure_error, margin = representations(name)
    else:
        reps, multiplication = learned_reps, learned_table
        closure_error = float(np.abs(reps[:, None] @ reps[None, :] - reps[multiplication.numpy()]).max())
        scores = reps.reshape(len(reps), 16) @ reps.reshape(len(reps), 16).T
        np.fill_diagonal(scores, -np.inf)
        margin = float(4 - scores.max())
        assert closure_error < 1e-10 and margin > 1.9
    left, right, output, coefficient_hash = strassen_factors()
    model = build_core("N6s", len(reps), len(reps), 128)
    # 17 separated coordinates: no active coordinate is in another's degree-8
    # neighborhood. Other coordinates carry the designated NOW key only.
    coordinates = torch.arange(17) * 7
    assert not model.A[coordinates[:, None], coordinates[None, :]].any()
    constant, content = coordinates[0], coordinates[1:]
    for parameter in model.parameters():
        parameter.zero_()
    model.E[:, constant] = epsilon
    model.E[:, content] = epsilon * torch.tensor(reps.reshape(len(reps), 16), dtype=torch.float32)
    model.now_c.fill_(1.)
    model.now_c[coordinates] = 0.
    model.lam_raw.fill_(math.log(.999 / .001))
    model.eta_raw.fill_(math.log(math.expm1(.5)))
    model.ng_c.fill_(math.log((1 - 1e-6) / 1e-6))
    model.now_rate_raw.fill_(math.log((1 - 1e-6) / 1e-6))
    model.rg_c.zero_()  # read gate=.5, beta=2*read_scale -> rd=read_scale*h
    model.now_beta_raw.fill_(math.log(math.expm1(2 * read_scale)))
    model.out.weight[:, content] = (logit_scale / epsilon) * torch.tensor(reps.reshape(len(reps), 16), dtype=torch.float32)
    model.bl_d[:49, content] = torch.tensor(left, dtype=torch.float32) / epsilon
    model.bl_h[:49, content] = torch.tensor(right, dtype=torch.float32) / (read_scale * epsilon)
    model.bl_h[:49, constant] = -torch.tensor(np.trace(right.reshape(49, 4, 4), axis1=1, axis2=2), dtype=torch.float32) / (read_scale * epsilon)
    model.bl_o[content, :49] = epsilon * torch.tensor(output.T, dtype=torch.float32)
    model.eval()
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.contiguous().numpy().tobytes())
    return model, multiplication, coordinates, {"group": name, "symbols": len(reps),
        "supplied_algebra": learned_reps is None,
        "status": "designed_expressivity_ceiling_not_learned_benchmark", "bilinear_products": 49,
        "configured_rank": model.bilinear, "epsilon": epsilon, "read_scale": read_scale,
        "compiled_state_sha256": digest.hexdigest(),
        "logit_scale": logit_scale, "representation_closure_error": closure_error,
        "unscaled_template_margin": margin, "exact_integer_bilinear_coefficient_hash": coefficient_hash}


@torch.no_grad()
def check(name):
    model, multiplication, coordinates, result = compile_medium(name)
    m = multiplication.shape[0]
    a, b = torch.meshgrid(torch.arange(m), torch.arange(m), indexing="ij")
    pairs = torch.stack((a.flatten(), b.flatten()), -1)
    truth = torch.stack((a.flatten(), multiplication[b.flatten(), a.flatten()]), -1)
    table_errors = 0
    for offset in range(0, len(pairs), 256):
        predicted = model.forward_seq(pairs[offset:offset + 256]).argmax(-1)
        table_errors += int((predicted != truth[offset:offset + 256]).sum())
    assert table_errors == 0
    result["exhaustive_two_token_sequences"] = len(pairs)
    result["exhaustive_table_token_errors"] = table_errors
    result["lengths"] = {}
    for length in (64, 256, 1024):
        x, y = word_problem(64, length, torch.Generator().manual_seed(8100 + length), name)
        state = model.init_state(64)
        errors = no_write_errors = 0
        no_write_state = model.init_state(64)
        max_slot_relative_error = 0.
        max_inactive_activity = 0.
        inactive = torch.ones(128, dtype=torch.bool)
        inactive[coordinates] = False
        for t in range(length):
            drive = model.E[x[:, t]]
            state = model.step(state, drive)
            no_write_state = model.step(no_write_state, drive, write=False)
            errors += int((model.out(state[0]).argmax(-1) != y[:, t]).sum())
            no_write_errors += int((model.out(no_write_state[0]).argmax(-1) != y[:, t]).sum())
            relative = (model.slot(state[1]) - model.E[y[:, t]]).norm(dim=-1) / result["epsilon"]
            max_slot_relative_error = max(max_slot_relative_error, relative.max().item())
            max_inactive_activity = max(max_inactive_activity, state[0][:, inactive].abs().max().item())
        assert errors == 0 and max_inactive_activity == 0
        assert no_write_errors > length * 64 * .8
        result["lengths"][str(length)] = {"episodes": 64, "token_errors": errors,
            "no_write_token_errors": no_write_errors, "max_slot_relative_error": max_slot_relative_error,
            "max_inactive_activity": max_inactive_activity}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "core_sha256": hashlib.sha256((ROOT / "rdm/core.py").read_bytes()).hexdigest(),
              "real_arithmetic_certificate": neighborhood_certificate(),
              "torch": torch.__version__, "numpy": np.__version__, "results": [check("A5"), check("S5")]}
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)
