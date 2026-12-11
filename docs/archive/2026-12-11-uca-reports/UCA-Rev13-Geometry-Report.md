# UCA rev13 geometry experiment: is the memory advantage geometric rather than oscillatory?

Date: 2026-12-09. Preregistration (frozen before the first run): `osc/experiments/preregistration_geometry.json`. Runner: `osc/experiments/geometry.py`. Rows: `osc/results/geometry_rows_{0,1,2}.jsonl`; summary: `osc/results/geometry_summary.json` (code hash d8eb3b1d…). 135 runs: 9 models × 5 tasks × 3 seeds, 400 steps, parameters matched to 7,256 ± 15%.

## Verdict (preregistered canon rule)

**rev13 is not canonical.** T1 failed.

| Criterion | Result |
|---|---|
| T1 not oscillation (R ≥ Cf − 0.05 on recall60 and recall120) | **fail**: recall120 R 0.508 vs Cf 1.000 |
| T2 direction, not amplitude (Cf and R, recall60) | **pass**: amplitude scramble changes nothing; phase randomization drops ≥ 0.87 |
| T4 relational robustness is the readout | **pass**: Hq keeps 1.000 under global rotation; Cf drops to 0.351 |
| T5 amplitude unnecessary (N ≥ Cf − 0.05, recall60) | **pass**: N 1.000 |

## Accuracy (mean of 3 seeds; chance 0.125)

| Model | recall60 | recall120 | binding2 | binding4 | transform20 |
|---|---|---|---|---|---|
| A GRU | 0.128 | 0.128 | 0.564 | 0.403 | **1.000** |
| IRNN | 1.000 | 0.752 | 0.564 | 0.393 | 0.969 |
| ORNN | 1.000 | 0.456 | 0.560 | 0.395 | **1.000** |
| LRU | 1.000 | **1.000** | 0.567 | 0.405 | 0.263 |
| Cf oscillator | 1.000 | **1.000** | 0.560 | 0.410 | 0.269 |
| R (ω = 0) | 1.000 | 0.508 | 0.569 | 0.406 | 0.227 |
| Hq relational only | 1.000 | **1.000** | 0.557 | 0.407 | **1.000** |
| N unit modulus | 1.000 | 0.921 | 0.559 | 0.376 | **1.000** |
| Fz frozen coupling | 1.000 | **1.000** | 0.575 | 0.413 | 0.265 |

## What it tells us

1. **The rev12.5 "oscillators beat the GRU" lead was a weak-baseline artifact.** IRNN, ORNN and LRU all solve recall60. At recall120 only the LRU and the complex-state models with learnable ω (Cf, Hq, Fz) are perfect on every seed. So H2a (geometric beats the *best* conventional memory) is **not supported** for recall: the LRU, a known linear complex-diagonal memory, ties.
2. **R does not train stably at long delays (T1's failure), and the reason is confounded.** R reached 1.000, 0.000 and 0.525 on its three seeds. The 0.000 is genuine, and was checked by retraining: R's training does not converge. It cycles every 10–15 steps between correct answers and one consistent wrong permutation of the classes (for example, 0→4), and seed 1 stopped in a bad phase. Cf, with learnable ω, converged on every seed (final loss ≈ 2·10⁻⁴). **But the integrator is forward Euler, which grows |z| by √(1+ω²Δt²) per substep (≈ 1.044 at ω = 3).** A nonzero ω therefore adds amplitude growth as well as rotation (research/02). The difference between R and Cf can't be attributed to rotation until the rotation is applied exactly ($z\leftarrow e^{\mathrm i\omega\Delta t}z$). H2b remains **untested**.
3. **Information is in direction, not magnitude (T2, T5).** This holds across every complex-state model, and unit-modulus states (N) work.
4. **The relational readout does what it was designed to do (T4).** It is invariant to global rotation, as the algebra says. That makes T4 a check of a readout identity, not evidence for a hypothesis (research/04).
5. **Transformation needs a multiplicative interaction with the last input.** Linear-readout models (LRU, Cf, R, Fz) fail transform20 at about 0.26. Models with a product or normalization step (GRU gates, Hq's bilinear edges, N's normalization) solve it.
6. **Binding is solved by nobody.** The plateaus equal the accuracy of strategies that use no key information. Simulated over 200,000 trials: guess one of the shown values at random scores 0.561 (2 pairs) / 0.343 (4 pairs); guess the most frequent shown value scores 0.5625 / **0.4121** (exact enumeration, research/04). Observed: 0.56–0.58 and 0.38–0.41. So every model learned the value counts, and none used the key.

## Limitations

Forward-Euler integration confounds rotation with growth (research/02). Memory may come from attractors rather than neutral dynamics; this is untested, and a fixed-point / Jacobian check is needed. Three seeds (research/03 recommends ≥ 10 for gates); 400 steps; one parameter budget; CPU. The diagnostics (effective dimensionality, coherence) are snapshot measures, with caveats listed in research/03.

## Follow-up

Points 5 and 6 led to rev13.1: phasor binding, an explicitly geometric operator (bind-write and unbind-readout). It was developed on seed 0 and confirmed on fresh seeds 10–14 under a new preregistration (`preregistration_geo2.json`). Results: `docs/current/UCA-Rev13.1-Confirmation-Report.md`.
