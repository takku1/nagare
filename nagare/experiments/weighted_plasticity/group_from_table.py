"""Recover orthogonal group codes from labeled transitions, not permutations.

This is an offline group-prior/spectral compiler control, NOT the AdamW industry
protocol or emergent algebra. A finite-state lookup trained on the same complete
table is an exact conventional control. Online execution uses the real N6s core.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from group_ceiling import compile_medium, group, word_problem


def recover(table, seed):
    """Only labeled token triples enter this learner; no permutation data."""
    n = len(table)
    target = np.arange(n)
    assert all(np.array_equal(np.sort(row), target) for row in table)
    assert all(np.array_equal(np.sort(column), target) for column in table.T)
    identities = [i for i in range(n) if np.array_equal(table[i], target) and np.array_equal(table[:, i], target)]
    assert len(identities) == 1
    for a in range(n):
        assert np.array_equal(table[table[a, :, None], target[None, :]], table[a, table])
    # A generic symmetric combination of right-regular operators commutes with
    # all left-regular operators. Its eigenspaces are invariant left subspaces.
    rng = np.random.default_rng(seed)
    commutant = np.zeros((n, n))
    for g, weight in enumerate(rng.normal(size=n)):
        commutant[table[:, g], target] += weight
    commutant = (commutant + commutant.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(commutant)
    clusters = []
    start = 0
    for stop in range(1, n + 1):
        if stop == n or abs(eigenvalues[stop] - eigenvalues[start]) > 1e-8:
            clusters.append((start, stop))
            start = stop
    for start, stop in clusters:
        if stop - start != 4:
            continue
        basis = eigenvectors[:, start:stop]
        reps = []
        for g in range(n):
            acted = np.empty_like(basis)
            acted[table[g]] = basis
            reps.append(basis.T @ acted)
        reps = np.stack(reps)
        scores = reps.reshape(n, 16) @ reps.reshape(n, 16).T
        np.fill_diagonal(scores, -np.inf)
        if 4 - scores.max() > 1e-3:  # require distinct codes, not a quotient
            closure = float(np.abs(reps[:, None] @ reps[None, :] - reps[table]).max())
            orthogonality = float(np.abs(reps @ reps.transpose(0, 2, 1) - np.eye(4)).max())
            assert closure < 1e-10 and orthogonality < 1e-10
            return reps, {"identity_token_inferred": identities[0], "seed": seed,
                          "selected_eigenvalue": float(eigenvalues[start]),
                          "eigenspace_dimension": 4, "closure_error": closure,
                          "orthogonality_error": orthogonality,
                          "template_margin": float(4 - scores.max())}
    raise RuntimeError("No faithful four-dimensional invariant subspace found")


@torch.no_grad()
def experiment(name, seed):
    # Dataset owner supplies exhaustive two-token labels, then relabels ALL IDs.
    # The learner below receives only that table, not the original permutations.
    _, original = group(name)
    n = len(original)
    shuffle = np.random.default_rng(seed).permutation(n)
    inverse = np.argsort(shuffle)
    table = inverse[original.numpy()[shuffle[:, None], shuffle[None, :]]]
    reps, evidence = recover(table, seed + 100)
    model, _, _, compiled = compile_medium(name, learned_reps=reps, learned_table=torch.tensor(table))
    # Exhaustive learned transition table, evaluated through the actual medium.
    a, b = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    pairs = torch.stack((a.flatten(), b.flatten()), -1)
    truth = torch.stack((a.flatten(), torch.tensor(table)[b.flatten(), a.flatten()]), -1)
    errors = 0
    for begin in range(0, len(pairs), 256):
        errors += int((model.forward_seq(pairs[begin:begin + 256]).argmax(-1) != truth[begin:begin + 256]).sum())
    assert errors == 0
    lengths = {}
    for length in (64, 256, 1024):
        x, y = word_problem(64, length, torch.Generator().manual_seed(seed + length), name)
        x, y = torch.tensor(inverse[x.numpy()]), torch.tensor(inverse[y.numpy()])
        predicted = model.forward_seq(x).argmax(-1)
        assert torch.equal(predicted, y)
        # Conventional FSM: the same fully observed transition labels suffice.
        running = x[:, 0]
        exact = [running]
        mapping = torch.tensor(table)
        for t in range(1, length):
            running = mapping[x[:, t], running]
            exact.append(running)
        assert torch.equal(torch.stack(exact, 1), y)
        lengths[str(length)] = {"episodes": 64, "medium_token_accuracy": 1., "finite_state_lookup_accuracy": 1.}
    return {"group": name, "seed": seed, "training_two_token_sequences": n * n,
            "training_protocol": "exhaustive labeled table, group-axiom prior and offline spectral compiler",
            "label_permutation_sha256": hashlib.sha256(shuffle.tobytes()).hexdigest(),
            "training_table_sha256": hashlib.sha256(table.tobytes()).hexdigest(),
            "representation": evidence, "compiled": compiled,
            "table_token_errors": errors, "lengths": lengths,
            "scope": "data-derived structured control; not AdamW or medium superiority over finite automata"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "compiler_sha256": hashlib.sha256(Path(__file__).with_name("group_ceiling.py").read_bytes()).hexdigest(),
              "results": [experiment(name, seed) for name in ("A5", "S5") for seed in (100, 101, 102)]}
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)
