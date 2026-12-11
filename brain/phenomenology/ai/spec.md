# Proposed spec: retention–protention buffer (RPB)

**What it is.** A short, ordered, fading buffer of the last w impressions, with a protention head. It sits between input and the slots in the HPM.

## Definition

- **Impression:** ι_t = E x_t ∈ ℝ^n.

**Retention, variant A (explicit delay line):**
- R_t = [ι_t, λρ^{(1)}_{t−1}, …, λρ^{(w−1)}_{t−1}] ∈ ℝ^{w×n}, a shift register with fading λ ∈ (0, 1].
- Revision: for j ≤ l, ρ^{(j)}_t ← ρ^{(j)}_t + α·g(ι_t, ρ^{(j)}_t).

**Retention, variant B (Laplace / time-cell memory, scale-invariant;** Shankar & Howard 2012):
- leaky integrators with a spectrum of rates s_k: F_k(t) = e^{−s_k} F_k(t−1) + ι_t;
- an approximate inverse gives a log-compressed timeline of the past.

**Protention:** π_t = W_π · vec(R_t) (+ slot and S terms). Fulfilment error: ε_{t+1} = ι_{t+1} − π_t.

**Commitment:** an item at depth l is offered to slot entry with relevance ρ.

## Properties to verify

- **T1 Time-since:** a linear decoder recovers the age j ≤ w of a marker with R² > 0.9 (variant A). For variant B: log-scaled resolution (constant Weber fraction).
- **T2 Order:** pairwise order within w is decodable at ≥ 95%.
- **T3 Revision:** with α > 0, an ambiguous impression is relabelled by later disambiguation within l steps, and not after.
- **T4 Independence from S:** all of T1–T3 hold with S frozen, since the buffer is presence, not storage.

## Smoke tests (standalone NumPy)

1. **S1** Variant A, w = 8: decode age and order. **Pass:** T1 and T2.
2. **S2** Variant B with 16 rates: decode log-age. **Pass:** Weber-like constant relative error, ±20% across ages 1–64.
3. **S3** Revision (rabbit analogue). **Pass:** T3 holds for δ ≤ l and fails for δ > l.
4. **S4 Nagare:** add the RPB to RDM-01 and rerun NB1 (`freeze_S`). **Pass:** D ≤ w recall survives amnesia (PHB5 / PHD1). Owned by the Nagare agent.

**Location when built:** `nagare/experiments/heldpresent/rpb_smoke.py`.
