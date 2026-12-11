# Proposed spec: curriculum runner (CUR) + A-not-B task (DB1)

**What it is.** A runner that trains one model through the curriculum stages C0–C7 (`curriculum.md`), with interleaving, oracle fading and bifurcation logging. It includes the A-not-B generator.

## Components

**`anotb(n, nA, D, g)`.** Generates [k, A] × nA, [k, B], D distractors, QUERY, k → B. A draft exists, unrun: `nagare/experiments/probes/db1_a_not_b.py`.

**`Curriculum(stages, exit_criteria, interleave=0.2, fade={'oracle_cue': schedule})`:**
- train on stage s until its exit criterion is met on held-out data;
- keep a fraction `interleave` of batches from earlier stages;
- the oracle cue strength decays by schedule (scaffolding, DP12).

**Logging.** At every checkpoint, record the critical delay Δ\* on DB1 (the largest D with B-accuracy ≥ 0.75) to detect bifurcations (DB6).

## Analysis: the A-not-B critical delay

For each arm, fit Δ\*(n_A). The prediction (`../05-developmental-models/01-computational-models.md`):

$$\Delta^* = \frac{\log(H_0 / (n_A \delta))}{\log(1/\rho)}$$

- leaky holds show finite Δ\*, falling with n_A;
- latched holds show Δ\* = ∞ (beyond the test range).

## Smoke tests

1. **S1 Generator.** The target is always B ≠ A; length = 2(nA+1) + D + 2. **Pass:** 100% over 10,000 samples.
2. **S2 Oracle signatures.**
   - a leaky-integrator oracle (latent bias ∝ n_A; active trace H₀ρ^D) reproduces the Δ\* formula: fitted ρ within 5% of the true value;
   - a latch oracle is flat.
3. **S3 Curriculum mechanics.** A toy two-stage curriculum advances on its exit criterion, interleaves at the set rate (±2%), and the oracle-cue schedule is applied.
4. **S4 Nagare.** DB1 on A2, A3s, A3sX and A3sL, then on HP arms (owned by the Nagare agent).

**Location when built:** `nagare/rdm/curriculum.py`, `nagare/experiments/probes/db1_a_not_b.py` (exists, unrun), `cur_smoke.py`.
