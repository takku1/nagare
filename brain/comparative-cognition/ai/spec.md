# Proposed spec: continuous held slot (CHS), a ring-attractor slot

**What it is.** An optional slot type for the Held Present Machine. It holds a continuous variable (angle or 2-D vector), modelled on the insect central complex.

## Definition (discrete time)

- **State:** a ring of M units, h ∈ ℝ^M, with angles θ_i = 2πi/M.
- **Recurrent weights:** W_ij = J₀ + J₁ cos(θ_i − θ_j), with J₁ large enough for a self-sustained bump (local excitation, global inhibition).
- **Shift input:** an angular velocity ω enters through asymmetric weights, W^±_ij = J₁ cos(θ_i − θ_j ∓ Δ), weighted by ±ω.
- **Update:** h_{t+1} = h_t + dt·(−h_t + W·φ(h_t) + ω_t(W⁺ − W⁻)φ(h_t) + g_t·x_t).
  - φ is the activation function.
  - g_t is the HPM entry gate. g = 0 blocks external input; ω updates are still allowed.
- **Readout:** the population vector, θ̂ = arg Σ_i φ(h_i) e^{iθ_i}.

## Properties to verify

- **Q1 Persistence:** with ω = 0 and g = 0, the drift of θ̂ is ≤ ε per step (noise-limited diffusion; no decay of the bump amplitude).
- **Q2 Integration:** θ̂_T − θ̂_0 ≈ Σ ω_t dt, with a linear gain over a range of ω.
- **Q3 Protection:** with g = 0, distractor inputs do not move θ̂.
- **Q4 Release / reset:** g = 1 with a strong cue re-centres the bump at the cue angle.

## Smoke tests (standalone NumPy, no Nagare dependency)

1. **S1 Persistence.** M = 64; place a bump; run 1,000 steps with no input and small noise σ. **Pass:** amplitude ≥ 90% of initial; angular drift consistent with diffusion (variance ∝ steps).
2. **S2 Integration.** Apply a constant ω for 200 steps. **Pass:** linear fit of θ̂ vs Σω with R² > 0.99.
3. **S3 Protection.** Apply random distractor bumps with g = 0. **Pass:** |Δθ̂| < 5°. With g = 1: the bump is captured.
4. **S4 CB1 in Nagare.** Train or embed CHS and compare it with the RDM-01 arms on heading hold in darkness (owned by the Nagare agent).

**Location when built:** `nagare/experiments/heldpresent/chs_smoke.py` (S1–S3 are standalone).
