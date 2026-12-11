# UCA rev13.1 confirmation: geometric fabric with phasor binding

Date: 2026-12-09. Preregistration (frozen before the first confirmation run): `osc/experiments/preregistration_geo2.json`. Model: `osc/osc/geo2.py` (GX). Runner: `osc/experiments/geometry2.py`. Rows: `osc/results/geo2_rows_{10..14}.jsonl`; summary: `osc/results/geo2_summary.json` (code hash 3829c4cb…). 250 runs: 10 models × 5 tasks × 5 fresh seeds (never used in development), 1,000 steps each, parameters matched to 7,256 ± 15%.

## Verdict (preregistered canon rule)

**rev13.1 is not canonical.** C3 failed on its transformation half. On performance, GX scored **perfectly on every task on every fresh seed**.

| Criterion | Result |
|---|---|
| C1 perfect (GX ≥ 0.99 on every task) | **pass**: recall60 1.000, recall120 1.000, binding2 1.000, binding4 0.997, transform20 1.000 |
| C2 beats conventional on binding (≥ best + 0.10) | **pass**: binding4 0.997 vs best conventional 0.414 (LRU) |
| C3 mechanism is causal | **fail**: binding4 GX − no-bind = 0.997 − 0.418 = 0.58 ✓; transform20 GX − no-unbind = 1.000 − 0.759 = **0.241 < 0.30** ✗ |
| C4 geometric (binding4: phase drop ≥ 0.30, amplitude drop ≤ 0.05) | **pass**: phase 0.997 → 0.547 (drop 0.45); amplitude 0.997 → 0.998 |

## Accuracy (mean of 5 seeds; chance 0.125; binding key-blind ceilings 0.5625 / 0.4121)

| Model | recall60 | recall120 | binding2 | binding4 | transform20 |
|---|---|---|---|---|---|
| A GRU | 0.128 | — | 0.571 | 0.407 | 1.000 |
| IRNN | 1.000 | — | 0.567 | 0.396 | 1.000 |
| ORNN | 0.903 | — | 0.572 | 0.390 | 1.000 |
| LRU | 1.000 | — | 0.560 | 0.414 | 0.268 |
| Cf oscillator | 1.000 | 1.000 | 0.564 | 0.410 | 0.248 |
| Hq relational | 1.000 | 1.000 | 0.566 | 0.410 | 1.000 |
| **GX** | **1.000** | **1.000** | **1.000** | **0.997** | **1.000** |
| GX, no bind | 1.000 | 1.000 | 0.581 | 0.418 | 1.000 |
| GX, no unbind | 1.000 | 0.800 | 0.558 | 0.417 | 0.759 |
| GX, ω = 0 | 1.000 | 0.706 | 1.000 | 1.000 | 1.000 |

The conventional models' recall120 values are in `geo2_summary.json`. Seed-level values are in the rows.

## What it tells us

1. **Binding is solved, and the solution is geometric.** GX binds on every fresh seed (binding4 0.995–0.999), against a 0.41 plateau for all nine other models. Removing either operator returns it to the key-blind ceiling: no bind 0.418, no unbind 0.417. Phase randomization costs 0.45 and amplitude scaling costs nothing. This moves phasor binding from [DEV] to [OBS] for this task family.
2. **The development claim "transformation needs unbind-readout" was overstated.** It came from one seed. Without unbind, GX still solved transform20 on 3 of 5 seeds (1.0, 0.85, 0.82, 0.13, 1.0). Unbind makes transformation **reliable**, not possible. The nonlinear dynamics can sometimes learn the product alone. This is why C3 fails, and the failure is informative.
3. **The ω = 0 instability replicates.** GX with ω = 0 reached recall120 0.706 (seeds 1.0, 1.0, 0.77, 0.12, 0.64), the same pattern as rev13's R. GX also uses forward Euler, so this is still confounded with growth (research/02). It is also consistent with E13: our coupling init starts with a Jacobian radius of about 1.10, so learnable ω may be compensating for growth. Rev14 Stage 1b tests both fixes (exact rotation, init 0.2/√N).
4. **Caveat on C2: it compares substrate plus prior against no prior.** Bind-write uses the previous token by construction, and the conventional baselines had no such input. The fair comparison, against a bigram-input GRU and a gated GRU, is rev14 Stage 1b (research/04). C2's pass therefore shows the *combination* works, not that the substrate beats a conventional model given the same prior.
5. **Mid-sequence phase scramble leaves GX at 0.547, above the key-blind 0.41.** The scramble happens after half the pairs. Pairs written after it stay intact, which is consistent with binding happening at write time.

## Deviations from the preregistration

- Seeds were raised from 3 to 5 **before** any confirmation row existed (recorded in the preregistration).
- The descriptive diagnostic `diagnostics()` crashed seed 13 on its last two rows: `eigh` failed to converge. It was patched to use singular values in float64, and the two rows were resumed. The diagnostic feeds no gate and plays no part in training. The code hash therefore covers the patched file, and all other rows were produced before the patch.

## Limitations

- 5 seeds (research/03 recommends ≥ 10 for gates) and 1,000 steps.
- One task family. The original binding task has values drawn with replacement; binding_graded with swap twins is the stronger test (rev14 §16).
- No matched-prior controls; forward-Euler integration; coupling init above the neutral criterion (E13).

## Consequences for rev14

- E10 moves to [OBS], for binding with the previous-token prior on this task family.
- The transformation mechanism is restated: unbind improves reliability.
- Stage 1b must add: matched-prior controls, exact rotation, the corrected init, and binding_graded at 10 seeds.
