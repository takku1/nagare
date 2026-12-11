# Proposed spec: lesion protocol harness (LPH)

**What it is.** A reusable harness that applies the D1–D7 lesions to any Nagare checkpoint, runs a task battery, and calls dissociations with single-case statistics. It turns `dissociations.md` into code. NB1 (`nagare/experiments/probes/nb1_amnesia.py`) is its first hand-built instance.

## Interface

```
lesion(model, kind, fraction, seed) -> hook | modified model
  kind ∈ {s_write_off, s_erase, s_noise, gate_open, rho_zero, release_off,
          monitor_off, cut_long_edges, gain_scale, readout_clamp}

run_battery(model, hooks, tasks) -> {task: accuracy, d′, c, error_types}

call_dissociation(intact_dist, lesioned_A, lesioned_B, tasks=(t1, t2))
  -> {deficit_A_t1, normal_A_t2, diff_sig, classical | strong | trend}
```

`call_dissociation` uses Crawford–Garthwaite tests (Bayesian standardized difference test) against the distribution over intact seeds.

## Protocol

- N ≥ 20 intact seeds.
- Fractions f ∈ {0.1, 0.25, 0.5, 0.75}, with k ≥ 10 lesion samples for each.
- Random lesions of matched size as controls.
- Report full distributions and error-type tables.

## Smoke tests

1. **S1 Statistics.** Synthetic "patients" with known effect sizes. **Pass:** the Crawford–Howell t and the RSDT reproduce published worked examples (Crawford & Garthwaite 2005) to 3 decimals.
2. **S2 Planted dissociation.** A toy two-module model where module A serves task 1 and B serves task 2. **Pass:** lesion A → a classical dissociation (t1 impaired, t2 normal, difference significant); lesion B → the reverse.
3. **S3 Null control.** In a single homogeneous network, random lesions must **not** produce a "classical double dissociation" at a rate above α (Bullinaria & Chater check).
4. **S4 NB1 reproduction.** The harness reproduces the hand-built NB1 numbers (`s_write_off` during study; z wipe) within ±0.02.

**Location when built:** `nagare/analysis/lesion.py` + `nagare/experiments/probes/lph_smoke.py`.
