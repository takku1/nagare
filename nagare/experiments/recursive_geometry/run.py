"""Actual N128 Nagare DFA-5 screen; isolated outputs, one CPU thread."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
NAGARE = HERE.parents[1]
REPO = NAGARE.parent
sys.path.insert(0, str(NAGARE))
from rdm.core import CORE_ARMS, build_core
from rdm.recursive_geometry import RecursiveNagare
from rdm.tasks import OUT, SUITE, VOCAB
from environment import episode, raw_one_query, raw_query, raw_value

OUTPUT = NAGARE / "results/recursive_geometry"
SPEC = REPO / "docs/current/Nagare-Recursive-Geometry-Spec.md"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def snapshot(output):
    paths = ["nagare/results/bench.jsonl", "nagare/results/unified.jsonl", "nagare/results/nb1_amnesia.jsonl",
             "nagare/results/interference.jsonl", "nagare/results/release_probe.jsonl", "nagare/results/s3b_frozen.jsonl",
             "nagare/results/s3b_dfo.jsonl", "nagare/results/nooracle.jsonl", "nagare/results/report_probes.jsonl",
             "docs/current/Nagare-Core-Report.md", "docs/current/Nagare-RDM-Theory.md",
             "brain/SYNTHESIS.md", "brain/UNDERLYING-ANALYSIS.md", "archive/osc/results/geometry_summary.json",
             "archive/osc/results/geo2_summary.json", "archive/uca-tests/research/04-binding-and-phase.md"]
    records = []
    for relative in paths:
        path = REPO / relative
        data = path.read_bytes()
        record = dict(path=relative, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        if path.suffix == ".jsonl":
            rows, bad = [], 0
            for line in data.decode("utf-8-sig").splitlines():
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
            record.update(rows=len(rows), unparsed_lines=bad,
                          arms=sorted({str(r.get("arm", r.get("model", ""))) for r in rows}),
                          representative=rows[-2:])
        elif path.suffix == ".json":
            obj = json.loads(data)
            record["criteria"] = obj.get("criteria", {})
        records.append(record)
    save(output / "repository_evidence.json", records)
    return records


class Experiment(nn.Module):
    def __init__(self):
        super().__init__()
        self.medium = RecursiveNagare(8, 2, 128, now="none", dyn=True, geometry="G3", gamma=.5)
        self.adapter = nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 128))

    def forward_query(self, state, x, trace=None):
        b, count = x.shape[:2]
        repeated = tuple(t.repeat_interleave(count, 0) if t is not None else None for t in state)
        t = trace.repeat_interleave(count, 0) if trace is not None else None
        drive = self.adapter(raw_query(x).reshape(b * count, 8))
        result = self.medium.step(repeated, drive, write=False, decay=False, query_store=t)
        return self.medium.out(result[0]).reshape(b, count, 2)


def parameter_hash(model):
    return hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()


def transition(model, state, raw, trace, previous_raw, write=True):
    drive = model.adapter(raw)
    result = model.medium.step(state, drive, write=write, decay=write, query_store=trace)
    if model.medium.geometry == "G2" and write:
        trace = model.medium.trace_step(trace, previous_raw, drive, state[0])
    return result, trace, drive


def acquire_round(model, data, phase, turn, state, trace, previous_raw, write=True):
    for op in data["order"][phase][turn]:
        state, trace, previous_raw = transition(model, state, raw_one_query(data["x"][:, phase, turn, op], op), trace, previous_raw, write)
        state, trace, previous_raw = transition(model, state, raw_value(data["y"][:, phase, turn, op]), trace, previous_raw, write)
    return state, trace, previous_raw


def train(model, seed, steps, output):
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    logs, exposures = [], {f"G{i}": 0 for i in range(4)}
    for step in range(steps):
        arm = f"G{step % 4}"
        exposures[arm] += 1
        model.medium.geometry = arm
        model.medium.gamma = 0 if arm == "G0" else (.25 if (step // 4) % 2 else .5)
        data = episode([seed, step, 1], batch=8, rounds=2)
        state = model.medium.init_state(8)
        trace = torch.zeros(8, 128, 8) if arm == "G2" else None
        prev = torch.zeros(8, 128)
        losses = []
        for phase in range(3):
            for turn in range(2):
                state, trace, prev = acquire_round(model, data, phase, turn, state, trace, prev)
                predicted = model.forward_query(state, data["probe_x"], trace)
                losses.append((predicted - data["probe_y"][:, phase]).square().mean())
        loss = torch.stack(losses).mean()
        assert torch.isfinite(loss)
        optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        logs.append(float(loss.detach()))
        if (step + 1) % 50 == 0:
            print(f"seed {seed} step {step+1}/{steps} loss {np.mean(logs[-50:]):.4f}", flush=True)
    torch.save(model.state_dict(), output / f"continuous_{seed}.pt")
    return dict(seed=seed, steps=steps, first50=float(np.mean(logs[:50])), last50=float(np.mean(logs[-50:])),
                losses=logs, exposures=exposures)


def metric(predicted, correct, stable):
    sq = (predicted - correct).square()
    mse = float(sq.mean())
    energy = float(correct.square().mean())
    stable_mse = float(torch.stack([sq[b, op].mean() for b, op in enumerate(stable)]).mean())
    assert torch.isfinite(predicted).all()
    return dict(mse=mse, target_energy=energy, relative_rmse=(mse / (energy + 1e-9)) ** .5, stable_mse=stable_mse)


@torch.no_grad()
def evaluate(model, seed, episodes, output):
    rows, mechanisms = [], []
    before = parameter_hash(model)
    arms = [("G0", 0., True), ("G0", 0., False), ("G1", .5, True), ("G2", .5, True),
            *[("G3", g, True) for g in (.1, .25, .5, 1.)], ("G4", .5, True), ("G5", .5, True)]
    for ep in range(episodes):
        for regime in ("changing", "stationary", "fresh"):
            data = episode([seed, ep, 200], batch=1, rounds=4, regime=regime)
            for arm, gamma, write in arms:
                model.medium.geometry, model.medium.gamma = arm, gamma
                state = model.medium.init_state(1)
                trace = torch.zeros(1, 128, 8) if arm == "G2" else None
                prev = torch.zeros(1, 128)
                for phase in range(3):
                    for turn in range(5):
                        pred = model.forward_query(state, data["probe_x"], trace)
                        r = dict(seed=seed, episode=ep, regime=regime, arm=arm, gamma=gamma, write=write,
                                 phase=phase, examples_per_cue=turn, **metric(pred, data["probe_y"][:, phase], data["stable"]))
                        r["old_mapping_mse"] = float((pred - data["probe_y"][:, 0]).square().mean())
                        rows.append(r)
                        if turn == 4:
                            # Two recurrent query steps; predicted value is explicitly re-encoded.
                            x = data["probe_x"][:, 0]
                            one = model.medium.step(state, model.adapter(raw_one_query(x, 0)), write=False, decay=False, query_store=trace)
                            mid = model.medium.out(one[0])
                            two = model.medium.step(one, model.adapter(raw_one_query(mid, 2)), write=False, decay=False, query_store=trace)
                            actual = model.medium.out(two[0])
                            true_mid = torch.einsum("bij,bj->bi", data["m"][:, phase, 0], x) + data["offsets"][:, 0]
                            truth = torch.einsum("bij,bj->bi", data["m"][:, phase, 2], true_mid) + data["offsets"][:, 2]
                            r["composition_mse"] = float((actual - truth).square().mean())
                            break
                        old = state
                        state, trace, prev = acquire_round(model, data, phase, turn, state, trace, prev, write)
                        if arm == "G3" and gamma == .5 and phase == 1:
                            # Round-level finite change; standardized activity for channel isolation.
                            # Pool exactly the same five operations as the acquisition score.
                            store, newstore = old[1].repeat_interleave(5, 0), state[1].repeat_interleave(5, 0)
                            drive = model.adapter(raw_query(data["probe_x"]).reshape(5, 8))
                            delta = newstore - store
                            terms = model.medium.decomposition(store, delta, drive)
                            frozen_query = model.medium.query(store, drive)
                            intact = model.medium.query(newstore, drive)
                            z = state[0].repeat_interleave(5, 0)
                            slow = (model.medium.w_edges() * z[:, model.medium.nb]).sum(-1)
                            baseline = model.medium.a * z + slow + drive + model.medium.b
                            unclamped = model.medium.out(torch.tanh(baseline + model.medium.fast_read(newstore, intact)))
                            clamped = model.medium.out(torch.tanh(baseline + model.medium.fast_read(newstore, frozen_query)))
                            nowrite = model.medium.out(torch.tanh(baseline + model.medium.fast_read(store, frozen_query)))
                            target = data["probe_y"][:, phase].reshape(5, 2)
                            mechanisms.append(dict(seed=seed, episode=ep, regime=regime, round=turn,
                                                   intact_mse=float((unclamped-target).square().mean()),
                                                   addressing_clamp_mse=float((clamped-target).square().mean()),
                                                   no_write_mse=float((nowrite-target).square().mean()),
                                                   direct_norm=float(terms["direct"].norm()), address_norm=float(terms["address"].norm()),
                                                   cross_norm=float(terms["cross"].norm()), query_drift=float(terms["query_delta"].norm()),
                                                   exact_residual=float(terms["exact_residual"].abs().max())))
                    if arm == "G4" and phase == 0:
                        trace = state[1].clone()
    assert before == parameter_hash(model), "slow weights changed during evaluation"
    with (output / f"continuous_eval_{seed}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, allow_nan=False) + "\n")
    save(output / f"mechanisms_{seed}.json", mechanisms)
    return rows, mechanisms


def conventional(seed, episodes):
    rows = []
    for ep in range(episodes):
        data = episode([seed, ep, 200], batch=1, rounds=4)
        history = [[] for _ in range(5)]
        for phase in range(3):
            for turn in range(5):
                for arm in ("accumulated", "window6", "phase_oracle"):
                    pred = []
                    for op in range(5):
                        samples = history[op]
                        if arm == "window6": samples = samples[-6:]
                        if arm == "phase_oracle": samples = [t for t in samples if t[2] == phase]
                        if samples:
                            x = np.stack([t[0] for t in samples]); y = np.stack([t[1] for t in samples])
                            a = np.column_stack((x, np.ones(len(x))))
                            coef = np.linalg.lstsq(a, y, rcond=None)[0]
                            pred.append(np.r_[data["probe_x"][0, op].numpy(), 1.] @ coef)
                        else: pred.append(np.zeros(2))
                    predicted = torch.tensor(np.stack(pred)[None], dtype=torch.float32)
                    rows.append(dict(seed=seed, episode=ep, phase=phase, examples_per_cue=turn, arm=arm,
                                     **metric(predicted, data["probe_y"][:, phase], data["stable"])))
                if turn < 4:
                    for op in range(5):
                        history[op].append((data["x"][0, phase, turn, op].numpy(), data["y"][0, phase, turn, op].numpy(), phase))
    return rows


@torch.no_grad()
def checkpoints(output):
    rows = []
    for seed in (100, 101, 102):
        path = NAGARE / f"results/ckpt/unified/N5k_N128_singleT_6000_{seed}.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        base = build_core("N5k", VOCAB, OUT, 128)
        base.load_state_dict(saved); base.eval()
        candidate = RecursiveNagare(VOCAB, OUT, 128, **CORE_ARMS["N5k"])
        missing, unexpected = candidate.load_state_dict(saved, strict=False)
        assert set(missing) == {"query_left", "query_right"} and not unexpected
        candidate.eval()
        for task in ("bindperm2g", "reselectDmix"):
            x, y, *_ = SUITE[task][1](128, torch.Generator().manual_seed(71000 + seed))
            expected = base(x)
            for gamma in (0., .1, .25, .5, 1.):
                candidate.gamma = gamma
                actual = candidate(x)
                gap = float((actual - expected).abs().max())
                if gamma == 0: assert gap < 1e-5, gap
                rows.append(dict(seed=seed, task=task, gamma=gamma,
                                 accuracy=float(actual.argmax(-1).eq(y).float().mean()),
                                 base_accuracy=float(expected.argmax(-1).eq(y).float().mean()),
                                 max_logit_change=gap, checkpoint_sha256=digest(path)))
    save(output / "checkpoint_sensitivity.json", rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--evaluate-only-from", type=Path, help="Reuse saved training weights after evaluation-only repairs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    start = time.perf_counter()
    paths = [Path(__file__), HERE / "environment.py", NAGARE / "rdm/recursive_geometry.py", NAGARE / "rdm/core.py", SPEC]
    hashes = {str(p.relative_to(REPO)): digest(p) for p in paths}
    snapshot(args.output)
    ck = checkpoints(args.output)
    print("legacy checkpoint parity/sensitivity complete", flush=True)
    allrows, mechanisms, training, controls = [], [], [], []
    for seed in (6100, 6101, 6102):
        torch.manual_seed(seed)
        model = Experiment()
        if args.evaluate_only_from:
            model.load_state_dict(torch.load(args.evaluate_only_from / f"continuous_{seed}.pt", map_location="cpu", weights_only=True))
            previous_training = json.loads((args.evaluate_only_from / "training.json").read_text())
            training.append(next(t for t in previous_training if t["seed"] == seed))
        else:
            training.append(train(model, seed, args.steps, args.output))
        model.eval()
        rows, mech = evaluate(model, seed, args.episodes, args.output)
        allrows.extend(rows); mechanisms.extend(mech)
        controls.extend(conventional(seed, args.episodes))
        save(args.output / "training.json", training)
        print(f"seed {seed} evaluation complete", flush=True)
    save(args.output / "conventional.json", controls)
    summary = {}
    for arm, gamma, write in sorted({(r["arm"], r["gamma"], r["write"]) for r in allrows}):
        selected = [r for r in allrows if r["arm"] == arm and r["gamma"] == gamma and r["write"] == write and r["regime"] == "changing"]
        key = f"{arm}/{gamma}/{write}"
        summary[key] = {}
        for phase in range(3):
            p = [r for r in selected if r["phase"] == phase]
            for metric_name in ("mse", "stable_mse"):
                # Exclude zero-example probes from acquisition score, retain them in raw curves.
                values = [float(np.mean([r[metric_name] for r in p if r["seed"] == s and r["examples_per_cue"] > 0])) for s in (6100, 6101, 6102)]
                summary[key][f"phase{phase}_{metric_name}"] = dict(mean=float(np.mean(values)), seed_sd=float(np.std(values, ddof=1)), seed_means=values)
    g3 = summary["G3/0.5/True"]["phase1_mse"]["mean"]
    g0 = summary["G0/0.0/True"]["phase1_mse"]["mean"]
    g2 = summary["G2/0.5/True"]["phase1_mse"]["mean"]
    stable = summary["G3/0.5/True"]["phase1_stable_mse"]["mean"] <= 1.1 * summary["G0/0.0/True"]["phase1_stable_mse"]["mean"]
    changed = [m for m in mechanisms if m["regime"] == "changing"]
    clamp_damage = float(np.mean([m["addressing_clamp_mse"] - m["intact_mse"] for m in changed]))
    advantage = g0 - g3
    gate = g3 <= .9 * g0 and g3 <= .9 * g2 and stable and advantage > 0 and clamp_damage >= .5 * advantage
    # Other agent may change core while this run is active: detect and invalidate attribution.
    unchanged = all(digest(REPO / p) == h for p, h in hashes.items())
    meta = dict(status="exploratory_actual_nagare_recursive_query_screen", seconds=time.perf_counter()-start,
                source_hashes=hashes, source_unchanged=unchanged, steps=args.steps, episodes_per_seed=args.episodes,
                evaluation_rows=len(allrows), mechanism_rows=len(mechanisms), checkpoint_rows=len(ck),
                training=training, summary=summary, benefit_gate=gate, addressing_clamp_mean_damage=clamp_damage,
                training_checkpoint_source=str(args.evaluate_only_from) if args.evaluate_only_from else None,
                numpy=np.__version__, torch=torch.__version__, slow_parameters_allocated=sum(p.numel() for p in model.parameters()))
    save(args.output / "summary.json", meta)
    print(json.dumps({k: meta[k] for k in ("seconds", "evaluation_rows", "source_unchanged", "benefit_gate")}, indent=2))


if __name__ == "__main__":
    main()
