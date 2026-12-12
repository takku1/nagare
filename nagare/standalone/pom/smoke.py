"""Standalone POM development probe. Run with Python 3.12 and NumPy."""

import argparse
import json
import time
from pathlib import Path

import numpy as np


DT = 0.04
SEEDS = (10, 11, 12, 13, 14)
DETUNES = (0.0, 0.4, 0.8, 1.6, 3.2, 6.4)
ARMS = ("literal", "offset_fix", "gated_retention", "frequency_on", "slow_frequency",
        "writes_disabled", "writes_disabled_frequency", "isolated", "uncoupled")


def wrap(phase):
    return (phase + np.pi) % (2 * np.pi) - np.pi


def accuracy(phase, template):
    """Fraction of ring edges decoding the demonstrated offset within 0.2 rad."""
    residual = phase - template
    return np.mean(np.abs(wrap(np.roll(residual, 1, axis=-1) - residual)) < 0.2, axis=-1)


def lattice(seed, detune, arm):
    rng = np.random.default_rng(seed)
    # Two 64-node rings and a one-to-one cross-ring matching.
    template = rng.uniform(-1, 1, (2, 64))
    phase = rng.normal(0, 0.7, template.shape)
    gauge_phase = phase + 1.234
    frequency = rng.normal(0, 0.015, template.shape)
    demonstration = wrap(np.roll(template, 1, axis=1) - template)
    offsets = np.zeros_like(phase)
    strength = np.full_like(phase, 0.9)
    amplitude = np.ones_like(phase)
    gap = detune
    acquisition = np.full(2, -1)
    scores = []
    collective_gaps = []
    frequency_updates = 0
    adaptive = arm in ("frequency_on", "slow_frequency", "writes_disabled_frequency")
    no_write = arm in ("writes_disabled", "writes_disabled_frequency")
    sign = 1 if arm == "literal" else -1

    def velocity(state):
        edge = strength * np.sin(np.roll(state, 1, axis=1) - state + offsets)
        cross = np.sin(state[::-1] - state)
        return frequency + np.array([[0], [gap]]) + (
            edge - np.roll(edge, -1, axis=1) + cross_strength * cross
        )

    for step in range(850):
        attending = np.array([[step < 300], [step >= 300]])
        cross_strength = 0.0 if step < 300 or arm == "isolated" else 0.45
        cue = np.where(attending, 3.0, -3.0)
        alignment = np.cos(np.roll(phase, 1, axis=1) - phase + offsets)
        drive = cue + strength * np.roll(amplitude, 1, axis=1) * alignment
        amplitude += DT * (1 / (1 + np.exp(-drive)) - amplitude)
        high = amplitude > 0.5
        teaching = attending & high & np.roll(high, 1, axis=1)
        if no_write and step >= 300:
            teaching[:] = False
        retention_gate = 1.0 if arm in ("literal", "offset_fix") else teaching
        offsets += DT * sign * 0.8 * teaching * np.sin(demonstration + offsets)
        strength += DT * (0.08 * teaching * np.maximum(0, alignment)
                          - 0.08 * retention_gate * strength)
        if arm == "uncoupled":
            strength[:] = 0
        if adaptive and step >= 300:
            # Externally declared conflict window and B allocation. The observed
            # coherence loss sets the repulsion magnitude within a fixed band.
            mismatch = np.mean(np.abs(wrap(np.roll(phase[0], 1) - phase[0] + offsets[0])))
            if mismatch > 0.1 and gap < detune + 3.2:
                rate = 0.4 if arm == "slow_frequency" else 4.0
                gap = min(detune + 3.2, gap + DT * rate * (mismatch - 0.1))
                frequency_updates += 1
        speed = velocity(phase)
        collective_gaps.append(speed[1].mean() - speed[0].mean())
        phase += DT * speed
        gauge_phase += DT * velocity(gauge_phase)
        score = accuracy(phase, template)
        scores.append(score)
        acquired = (acquisition < 0) & (score >= 0.8) & attending[:, 0]
        acquisition[acquired] = step
    scores = np.asarray(scores)
    terminal_strength = float(strength[0].mean())
    gauge_error = float(np.max(np.abs(wrap(gauge_phase - phase - 1.234))))
    # Paired post-stream perturbation with stored coupling intact or lesioned.
    phase[0] += rng.normal(0, 0.35, 64)
    perturbed = phase.copy()
    recovery = []
    for lesion in (False, True):
        state = perturbed.copy()
        if lesion:
            strength[0] = 0
        for _ in range(150):
            state += DT * velocity(state)
        recovery.append(float(accuracy(state, template)[0]))
    return {
        "seed": seed, "arm": arm, "detune": detune, "final_gap": gap,
        "old_pre": float(scores[250:300, 0].mean()),
        "old_post": float(scores[-200:, 0].mean()),
        "old_min_window": float(scores[300:, 0].reshape(-1, 50).mean(axis=1).min()),
        "new_post": float(scores[-200:, 1].mean()),
        "old_steps": int(acquisition[0]),
        "new_steps": int(acquisition[1] - 300) if acquisition[1] >= 0 else -1,
        "frequency_updates": frequency_updates,
        "old_strength": terminal_strength,
        "final_collective_gap": float(np.mean(collective_gaps[-200:])),
        "old_recovered": recovery[0], "old_recovered_lesioned": recovery[1],
        "gauge_error": gauge_error,
    }


def composition():
    t = np.linspace(0, 2 * np.pi, 2048, endpoint=False)
    a, b = np.cos(7 * t), np.cos(11 * t)
    spectrum = np.abs(np.fft.rfft(a * b)) * 2 / t.size
    x = np.linspace(-5, 5, 101)
    translate = lambda value: value + 3
    double = lambda value: value * 2
    ab, ba = double(translate(x)), translate(double(x))
    # Same spectral features in either order, so the optimal order-blind
    # squared-error prediction is the midpoint on balanced ordered examples.
    midpoint = (ab + ba) / 2
    return {
        "difference_peak": spectrum[4], "sum_peak": spectrum[18],
        "largest_other_peak": np.delete(spectrum, [4, 18]).max(),
        "swap_feature_error": float(np.max(np.abs(a * b - b * a))),
        "unordered_rmse_floor": float(np.sqrt(np.mean((ab - midpoint) ** 2))),
        "ordered_affine_rmse": float(np.sqrt(np.mean((ab - (2 * x + 6)) ** 2))),
    }


def interference():
    # Exact unlocked Adler stationary mean from integrating dt=dpsi/psi_dot.
    gaps = np.array((1.1, 1.25, 1.5, 2, 3, 4, 6, 8, 12, 16))
    phase = np.linspace(0, 2 * np.pi, 8192, endpoint=False)
    weights = 1 / (gaps[:, None] - np.sin(phase))
    numerical = ((weights * np.sin(phase)).sum(axis=1) / weights.sum(axis=1))
    exact = 1 / (gaps + np.sqrt(gaps ** 2 - 1))
    errors = {}
    for label, feature in (("exponential", gaps), ("power", np.log(gaps))):
        fit = np.polyfit(feature[:6], np.log(numerical[:6]), 1)
        errors[label] = float(np.sqrt(np.mean(
            (np.polyval(fit, feature[6:]) - np.log(numerical[6:])) ** 2)))
    return {"quadrature_error": float(np.max(np.abs(numerical - exact))),
            "holdout_log_rmse": errors, "gaps": gaps.tolist(), "bias": numerical.tolist()}


def storage_control():
    """Equal-sized direct state under overwrite and explicit partition."""
    rng = np.random.default_rng(20)
    old, new = rng.uniform(-1, 1, (2, 64))
    # Both layouts allocate 128 real values, like the two rings' offsets.
    shared = np.zeros((2, 64))
    shared[0] = new
    partition = np.stack((old, new))
    return {name: [float(np.mean(np.abs(state[old_slot] - old) < 0.2)),
                   float(np.mean(np.abs(state[new_slot] - new) < 0.2))]
            for name, state, old_slot, new_slot in
            (("overwrite", shared, 0, 0), ("partition", partition, 0, 1))}


def economics():
    rng = np.random.default_rng(2)
    phase = rng.uniform(0, 2 * np.pi, 128)
    dst = np.repeat(np.arange(128), 8)
    src = (dst + np.tile(np.arange(1, 9), 128)) % 128
    rows = []
    for active in (128, 64, 32, 16):
        mask = (dst < active) & (src < active)
        for name in ("literal", "hard_gate"):
            # Fixed active set, compacted before timing.
            i, j = (dst[mask], src[mask]) if name == "hard_gate" else (dst, src)
            blocks = []
            for _ in range(5):
                start = time.perf_counter()
                for _ in range(1500):
                    np.bincount(i, np.sin(phase[j] - phase[i]), minlength=128)
                blocks.append((time.perf_counter() - start) / 1500)
            rows.append({"arm": name, "active": active, "edges": int(i.size),
                         "microseconds": float(np.median(blocks) * 1e6),
                         "min_us": min(blocks) * 1e6, "max_us": max(blocks) * 1e6})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    results = {"rows": [lattice(seed, gap, arm) for seed in SEEDS for gap in DETUNES
                        for arm in ARMS],
               "interference": interference(), "composition": composition(),
               "storage_control": storage_control(), "economics": economics()}
    results["elapsed_seconds"] = time.perf_counter() - start
    payload = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
