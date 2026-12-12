"""Reconcile raw evidence and replay genuine no-write trajectory counterfactuals."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

import run as experiment
from environment import episode, raw_one_query, raw_query, raw_value


def verify_pilot_compatibility(pilot):
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    env = load("pilot_env", pilot / "pilot_sources/environment.py")
    module = load("rdm.pilot_query", pilot / "pilot_sources/recursive_geometry.py")
    for seed in ([6100, 0, 1], [6101, 99, 1], [6102, 299, 1]):
        old, new = env.episode(seed, batch=8, rounds=2), episode(seed, batch=8, rounds=2)
        for key, value in old.items():
            if torch.is_tensor(value): assert torch.equal(value, new[key]), key
            else: assert value == new[key], key
    old = module.RecursiveNagare(8, 2, 128, now="none", dyn=True)
    new = experiment.RecursiveNagare(8, 2, 128, now="none", dyn=True)
    new.load_state_dict(old.state_dict())
    for arm in ("G0", "G1", "G2", "G3"):
        old.geometry = new.geometry = arm
        state = (torch.randn(2, 128), torch.randn(2, 128, 8) * .2, torch.randn(2, 128), None)
        drive, trace = torch.randn(2, 128), torch.randn(2, 128, 8)
        a, b = old.step(state, drive, query_store=trace), new.step(state, drive, query_store=trace)
        for x, y in zip(a, b):
            if x is not None: torch.testing.assert_close(x, y, atol=0, rtol=0)


@torch.no_grad()
def no_write_trajectories(pilot, validated):
    result, single_writes = [], []
    for seed in (6100, 6101, 6102):
        model = experiment.Experiment()
        model.load_state_dict(torch.load(pilot / f"continuous_{seed}.pt", map_location="cpu", weights_only=True))
        model.eval(); model.medium.geometry = "G3"; model.medium.gamma = .5
        reference = [json.loads(line) for line in (validated / f"continuous_eval_{seed}.jsonl").read_text().splitlines()]
        original_hash = experiment.parameter_hash(model)
        for ep in range(20):
            data = episode([seed, ep, 200], batch=1, rounds=4)
            state, trace, prev = model.medium.init_state(1), None, torch.zeros(1, 128)
            for phase in range(3):
                for turn in range(4):
                    old = state
                    if phase != 1:
                        state, trace, prev = experiment.acquire_round(model, data, phase, turn, state, trace, prev)
                    else:
                        for op in data["order"][phase][turn]:
                            observations = (("query", raw_one_query(data["x"][:, phase, turn, op], op)),
                                            ("value", raw_value(data["y"][:, phase, turn, op])))
                            for role, raw in observations:
                                prior = state
                                state, trace, prev = experiment.transition(model, state, raw, trace, prev)
                                store = prior[1].repeat_interleave(5, 0)
                                delta = (state[1] - prior[1]).repeat_interleave(5, 0)
                                probes = model.adapter(raw_query(data["probe_x"]).reshape(5, 8))
                                terms = model.medium.decomposition(store, delta, probes)
                                single_writes.append(dict(seed=seed, episode=ep, round=turn, observed_op=op, role=role,
                                                          direct_norm=float(terms["direct"].norm()),
                                                          address_norm=float(terms["address"].norm()),
                                                          cross_norm=float(terms["cross"].norm()),
                                                          first_order_remainder=float((terms["total"]-terms["first"]).norm()),
                                                          exact_residual=float(terms["exact_residual"].abs().max())))
                    if phase != 1: continue
                    counterfactual, _, _ = experiment.acquire_round(model, data, phase, turn, old, None, torch.zeros_like(prev), write=False)
                    intact = model.forward_query(state, data["probe_x"])
                    no_write = model.forward_query(counterfactual, data["probe_x"])
                    intact_mse = float((intact - data["probe_y"][:, phase]).square().mean())
                    expected = next(r["mse"] for r in reference if r["episode"] == ep and r["regime"] == "changing" and r["arm"] == "G3" and r["gamma"] == .5 and r["phase"] == 1 and r["examples_per_cue"] == turn + 1)
                    assert abs(intact_mse - expected) < 1e-8
                    assert torch.equal(counterfactual[1], old[1]), "no-write clone changed synapses"
                    result.append(dict(seed=seed, episode=ep, round=turn, intact_mse=intact_mse,
                                       full_no_write_round_mse=float((no_write - data["probe_y"][:, phase]).square().mean())))
        assert original_hash == experiment.parameter_hash(model)
    experiment.save(validated / "single_write_decomposition.json", single_writes)
    return result, single_writes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=Path, default=experiment.OUTPUT)
    parser.add_argument("--validated", type=Path, default=experiment.OUTPUT / "validated")
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify_pilot_compatibility(args.pilot)
    meta = json.loads((args.validated / "summary.json").read_text())
    assert meta["source_unchanged"]
    for path, sha in meta["source_hashes"].items():
        assert experiment.digest(experiment.REPO / path) == sha, path
    allrows = []
    for seed in (6100, 6101, 6102):
        rows = [json.loads(line) for line in (args.validated / f"continuous_eval_{seed}.jsonl").read_text().splitlines()]
        assert len(rows) == 9000
        allrows.extend(rows)
        for ep in range(20):
            for regime in ("changing", "stationary", "fresh"):
                for turn in range(5):
                    def get(arm):
                        return next(r for r in rows if r["episode"] == ep and r["regime"] == regime and r["arm"] == arm and r["gamma"] == .5 and r["phase"] == 0 and r["examples_per_cue"] == turn)
                    assert get("G3")["mse"] == get("G4")["mse"], "snapshot control differs before freeze"
        mechanisms = json.loads((args.validated / f"mechanisms_{seed}.json").read_text())
        assert max(r["exact_residual"] for r in mechanisms) < 1e-5
    for key, values in meta["summary"].items():
        arm, gamma, write = key.split("/")
        selected = [r for r in allrows if r["regime"] == "changing" and r["arm"] == arm and r["gamma"] == float(gamma) and str(r["write"]) == write and r["examples_per_cue"] > 0]
        for metric, summary in values.items():
            phase, kind = metric.split("_", 1)
            means = [float(np.mean([r[kind] for r in selected if r["seed"] == seed and r["phase"] == int(phase[-1])])) for seed in (6100, 6101, 6102)]
            np.testing.assert_allclose(means, summary["seed_means"], atol=1e-12, rtol=1e-12)
    counterfactuals, single_writes = no_write_trajectories(args.pilot, args.validated)
    assert len(single_writes) == 2400
    assert max(r["exact_residual"] for r in single_writes) < 1e-5
    summary = dict(status="PASS", source_sha256=experiment.digest(Path(__file__)),
                   checked_rows=len(allrows), full_counterfactual_rows=len(counterfactuals),
                   single_write_rows=len(single_writes),
                   single_write_mean_norms={k:float(np.mean([r[k] for r in single_writes])) for k in
                                           ("direct_norm", "address_norm", "cross_norm", "first_order_remainder")},
                   pilot_training_semantics_preserved=True, summary_aggregates_reconstructed=True,
                   snapshot_first_phase_equal=True, frozen_sources_verified=True,
                   true_no_write_round_mean_mse=float(np.mean([r["full_no_write_round_mse"] for r in counterfactuals])),
                   intact_mean_mse=float(np.mean([r["intact_mse"] for r in counterfactuals])),
                   counterfactuals=counterfactuals)
    experiment.save(args.validated / "independent_audit.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "counterfactuals"}, indent=2))


if __name__ == "__main__":
    main()
