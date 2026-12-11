# Proposed spec: HPM regime simulator (HPM-RS)

**What it is.** A small, standalone simulator of the Held Present Machine, with named control parameters. It sweeps them to reproduce the failure modes FM1–FM10 on a fixed battery, as a reference *before* the Nagare implementation.

## Model (discrete time, standalone NumPy)

- **Input:** a stream x_t of items, each with features (identity, salience s_t, value v_t, context c_t).
- **Slots:** K = 4. Each slot holds (item, ρ, age, context tag).

**Entry.** Item i enters if

$$\sigma\big(\beta_g(w_\rho \rho_t + w_s s_t - \tau)\big) > u$$

with u ~ U(0,1), and either a slot is free or the score exceeds the weakest slot. Here ρ_t = λ_v v_t is the value term.

**Holding:**
- held content decays with probability (1 − D) per step, where D is attractor depth (D = 1 is a perfect latch);
- held content is corrupted by noise with probability ∝ (1 − D).

**Release:**
- a held item is released when the task marks it done (with probability r);
- all items with the old context tag are released on a context change, if the change detector fires (threshold κ);
- the detector uses a precision-weighted prediction error with gain π_in.

**Integration.** Output = a combination of slot contents through coupling g_c. With g_c → 0, the output uses only one slot (no single resultant).

**Parameters:** θ = (τ, w_s, λ_v, β_g, D, r, κ, π_in, g_c).

## Battery

| Task | What it shows |
|---|---|
| G4-distract | hold 2 relevant items through 8 salient distractors |
| Switch | rule change at an unannounced time |
| Context-reset | the context changes; old items become stale |
| Future-need | items with differing later value |
| Integrate | an answer requires combining 2 slots |

## Smoke tests

1. **S1 Healthy setting.** A hand-set θ\* solves all 5 tasks at ≥ 90%.
2. **S2 Regime reproduction.** Each FM setting produces its predicted signature relative to θ\*:
   - FM1 (τ ↓, w_s ↑): G4-distract ↓, intrusions ↑;
   - FM2 (r ↓, D ↑): Switch perseveration ↑;
   - FM4 (D ↓): G4 ↓ through leak, with swap errors;
   - FM7 (g_c ↓): Integrate ↓, G4 spared;
   - FM8 (λ_v ↓): Future-need ↓, G4 at chance-level relevance;
   - FM10 (κ ↓): Context-reset false releases ↑, G4 ↓.
   **Pass:** every signature has the predicted sign, with p < 0.01 over 20 seeds.
3. **S3 Double dissociations.** CPD1 and CPD2 reproduced (Crawford–Garthwaite style versus the healthy distribution).
4. **S4 Parameter recovery.** Simulate with random θ; fit by maximum likelihood or simulation-based inference. **Pass:** recovery r > 0.7 for τ, r, D and g_c.

**Location when built:** `nagare/experiments/heldpresent/hpm_regimes.py` (standalone; no Nagare dependency).
