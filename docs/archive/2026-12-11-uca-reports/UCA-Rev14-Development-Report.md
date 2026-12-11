# UCA Rev14 development report (dev seeds 100–102)

**Date:** 2026-12-09
**Status:** development only. Nothing here is confirmation evidence. Seeds 100–102 were used for every choice below; no sealed test data was touched. Rev14.1 needs its own Stage 1b.0 preregistration on fresh seeds before any claim counts.

## 1. Bottom line

- The rev14 primitive passes recall, binding and transformation on all three dev seeds out of the box.
- Composition failed (0.51–0.65) because unbinding reads only the last token. A content-gated **query register** fixed it, but only once its gate started unsaturated. With gate bias −1, every substrate task scores 0.988–1.000 on all three seeds.
- Conventional controls (GRU, chrono-GRU, bigram GRU, LRU) cannot bind (pair-correct 0.03–0.06). The multiplicative GRU barely binds (0.08–0.13).
- **But the bilinear-write control matches our model on binding (0.97–0.99).** The binding advantage comes from a multiplicative write into the oscillator state, not from the phasor register specifically.
- No control has had the §19 learning-rate sweep, so no advantage is claimed yet.

## 2. Setup

| Item | Value |
|---|---|
| Code | `osc/osc/fabric14.py`, `tasks14.py`, `baselines14.py`, `osc/experiments/run14.py` |
| Budget | 1,000 steps, batch 64, Adam lr 3e-3, clip 1.0, best-validation checkpoint every 100 steps |
| Data seeds | train 1000+s, validation 5000+s, eval 9000+s, swap twins 9500+s |
| Size | matched to 7,256 parameters within 15% (GX14 39 units, 7,146 params) |
| Raw rows | `osc/results/dev14_{a..h}_{100,101,102}.jsonl` |
| Tests | `osc/tests/test_rev14.py`; full suite 46 passed |

Pair-correct (pc) counts a binding item correct only when the model also answers its swap twin correctly. Floors: 1/P² for scramble, about 1/64 uniform over shown values.

## 3. Rev14 baseline (sweep `dev14_a`)

| Task | GX14 (register bind) | GX14prev (previous-token bind) |
|---|---|---|
| recall120 | 1.000 ×3 | 1.000 ×3 |
| bg4, pair-correct | 0.993 / 0.989 / 0.996 | 0.996 / 0.988 / 0.993 |
| transform20 | 1.000 ×3 | 1.000 ×3 |
| transform_perm20 (non-commuting) | 1.000 / 0.989 / 1.000 | 1.000 ×3 |
| compose2 (key then operator) | 0.528 / 0.529 / 0.506 | 0.487 / 0.542 / 0.518 |
| compose2_opkey (operator then key) | 0.613 / 0.652 / 0.604 | 0.297 / 0.296 / 0.318 |

**Diagnosis.** The readout unbinds by the last token. In key-then-operator, the last token is the operator, so the model is key-blind. This is the §26 [OPEN] item "query must be the last token".

## 4. The composition fix

**Mechanism (GX14q).** A second phasor register tracks which recent token is the query:

q_t = (1 − c_t) q_{t−1} + c_t e^{iφ[x_t]}, with c_t = σ(u_c · [Re B, Im B of x_t] + b_c), and u_c = 0 at init.

The readout adds z_T ⊙ q̄_T / √(|q_T|² + ε_q²) (ε_q = 0.1), plus that feature unbound by the last token. This adds about 180 parameters, at 35 units (7,325 parameters), still within budget.

**Iterations (compose2, key then operator):**

| Step | Seed 100 | 101 | 102 | What it showed |
|---|---|---|---|---|
| rev14, last-token unbind | 0.528 | 0.529 | 0.506 | key-blind |
| + query register, b_c = 4 | 0.745 | 0.631 | 0.600 | helps, plateaus |
| same, 3,000 steps (seed 100) | 0.787 | — | — | not undertraining |
| learned gate at b_c = 4 | — | — | — | on operators c averages 0.52 (range 0.03–1.00); keys 0.96 |
| **oracle: gate forced shut on operators** | **1.000** | **1.000** | — | readout is sufficient; the gate is the bottleneck |
| b_c = +2 | 0.891 | 0.821 | 0.711 | |
| b_c = +1 | 0.991 | 0.985 | 0.840 | |
| b_c = 0 | 0.995 | 0.995 | 0.879 | seed 102 stays at 0.877 even at 2,000 steps |
| **b_c = −1** | **1.000** | **1.000** | **1.000** | chosen |
| b_c = −2 | 0.999 | 1.000 | 0.996 | |

**Interpretation.** At b_c = 4 the gate starts at c ≈ 0.98, where σ′ ≈ 0.018, so it gets almost no gradient and cannot learn to close on operators. A start that favors holding the register (b_c = −1, c ≈ 0.27) is best. This is an optimization fix and uses no task knowledge. The oracle was a diagnostic only and is not part of the model.

**Regression check at b_c = −1 (GX14qm1):**

| Task | Seed 100 | 101 | 102 |
|---|---|---|---|
| recall120 | 1.000 | 1.000 | 1.000 |
| bg4, pair-correct | 0.994 | 0.995 | 0.988 |
| transform20 | 1.000 | 1.000 | 1.000 |
| transform_perm20 | 1.000 | 1.000 | 1.000 |
| compose2 | 1.000 | 1.000 | 1.000 |
| compose2_opkey | 0.998 | 1.000 | 0.999 |

## 5. Matched controls (sweep `dev14_c`, lr 3e-3 only)

| Model | Params (units) | bg4 accuracy | bg4 pair-correct | compose2 |
|---|---|---|---|---|
| GRU | 38 hidden | 0.24–0.26 | 0.03–0.04 | 0.44–0.47 |
| ChronoGRU | 38 | 0.23–0.24 | 0.03–0.06 | 0.41 |
| BigramGRU | 31 | 0.24–0.26 | 0.03–0.04 | 0.45–0.46 |
| MulGRU | 30 | 0.31–0.37 | 0.08–0.13 | 0.54–0.72 |
| LRU | 117 | 0.23–0.26 | 0.04–0.05 | 0.21–0.25 |
| GX14bil (bilinear write) | 34 | 0.985–0.997 | 0.966–0.989 | 0.51–0.53 |
| GX14q, b_c = 4 | 35 | 0.993–0.999 | 0.984–0.997 | 0.60–0.75 |
| **GX14qm1, b_c = −1** | 35 | 0.994–0.997 | 0.988–0.995 | **1.000 ×3** |

**What this does and doesn't show:**
- The GRU family and LRU fail binding near the key-blind floor, the same pattern seen in rev12–rev13.
- GX14bil uses the same oscillator fabric with a bilinear write instead of the phasor bind, and it binds as well as GX. **On bg4, H3e (GX vs best matched-prior control, δ = 0.05) will most likely come out equivalent.** Any GX advantage has to appear at harder points: more pairs, smaller state, longer gaps, or composition. GX14bil does not have the query register, so the composition comparison is not yet like-for-like.
- The controls ran at one learning rate and finished in about 6 s. Some of the gap may be undertraining. The §19 per-arm learning-rate sweep is required before any comparison counts.

## 6. Against the target sheet (`uca-tests/target-benchmarks.md` §5)

| Target | Value | Dev status |
|---|---|---|
| recall120 | ≥ 99% | **met** (1.000 ×3) |
| recall240, 2× extrapolation | ≥ 99% / ≥ 95% | not run |
| binding P = 4, pair-correct | ≥ 95% | **met** (≥ 0.988) |
| binding P = 16 | ≥ 90% | not defined (needs a larger vocabulary; capacity curve) |
| transform | ≥ 99% | **met** |
| held-out non-commutative composition | ≥ 95% | in-distribution met; held-out combinations not run |
| single-hop composition | ≥ 95% | **met** (1.000 ×3, both orders ≥ 0.998) |
| advantage over best matched-prior control | ≥ 5 pp | **not met on bg4** (GX14bil ties); composition untested like-for-like |
| seed reliability | ≥ 95% | 3/3 dev seeds on every task |

## 7. Open problems, ranked

1. **The gate is a token classifier.** c_t depends only on the current token's embedding, so it cannot treat the same token differently by role. A same-token-different-role test is expected to fail. Fix to try: add the fabric state (or q_{t−1}) to the gate input.
2. **Harder gate tests not run:** several operators in a row, key A → key B → operator, distractors between key and operator, longer-than-trained sequences, and query drift D_query = 1 − Re⟨q_t, q_{t−1}⟩ / (|q_t||q_{t−1}| + ε) during operators.
3. **Gate gradients not measured directly.** Saturation is inferred from the bias sweep, not from logged σ′ or gradient norms.
4. **The controls' learning-rate sweep (§19)**, plus giving GX14bil the query register, for a like-for-like composition test.
5. recall240 and extrapolation; bg1–bg3; held-out composition combinations.
6. **The seed-102 sensitivity at b_c = 0** shows the fix is init-sensitive. Report this in the preregistration.

## 8. Next steps

1. Add a state-conditioned gate; build the role-conflict, multi-operator, distractor and length tests; log gate σ′ and D_query.
2. Run the §19 learning-rate grid for every arm, including GX14bil with the query register.
3. Freeze rev14.1 (Addendum A plus any gate change), hash the code, and write the Stage 1b.0 preregistration (10 fresh seeds).
4. Run Stage 1b.0, then the 1b preregistration and sealed run.

## 9. Deviations and notes

- **Rev14 changed during development.** The query register and b_c = −1 are recorded in rev14 Addendum A. This is allowed by the dev-only rule, but rev14.1 is a new model and needs its own preregistration.
- **b_c was chosen on validation data from the same 3 seeds** reported here, so these numbers are optimistic by construction.
- The oracle-gate run used task knowledge (which tokens are operators). It is a diagnostic, not a model.
