# UCA rev12 smoke report: coupled-oscillator substrate

Date: 2026-12-09. Spec: `uca-tests/unified-computational-architecture-rev12.md` §7. Preregistration (frozen before the first run): `osc/experiments/preregistration_smoke.json`. Rows: `osc/results/smoke_rows.jsonl`; summary: `osc/results/smoke_summary.json` (code hash 99ee89c1b9c9…). 36 runs: 6 models × 2 tasks × 3 seeds, 1,500 steps each, parameters matched at 7,149–7,328.

## Verdict (preregistered rule)

**Not yet worth a full study:** G2 failed.

| Gate | Result |
|---|---|
| G1 stable | **pass**: no NaN; max \|z\| = 144 < 1,000 |
| G2 learnable (C ≥ 0.5 on both tasks) | **fail**: delayed recall 1.000, binding 0.415 |
| G3 parity with GRU (within 0.10) | **pass**: recall 1.000 vs 1.000; binding 0.416 (B) vs 0.414 |
| G4 phase used (drop ≥ 0.10) | **pass**: model C drops by 0.865 (1.000 → 0.135) |

## Accuracy (mean of 3 seeds; chance 0.125; binding key-blind ceiling 0.412)

| Model | Recall | Recall, phase scrambled | Recall, amplitude scrambled | Binding | Binding, phase scrambled |
|---|---|---|---|---|---|
| A GRU | 1.000 | – | – | 0.414 | – |
| B linear | 1.000 | 0.154 | 1.000 | 0.416 | 0.353 |
| C nonlinear | 1.000 | 0.135 | 1.000 | 0.415 | 0.336 |
| D spectral magnitude | 1.000 | 0.165 | 1.000 | 0.397 | 0.377 |
| E combined | 1.000 | 0.157 | 1.000 | 0.400 | 0.367 |
| F sparse | 1.000 | 0.249 | 1.000 | 0.400 | 0.367 |

## What it tells us

- **The tasks did not separate the models.** Every model, the GRU included, reached ceiling on delayed recall (delay 20), and every model stalled near 0.41 on binding. So G2's failure is a failure of every architecture at this budget, not evidence against oscillators. The binding plateau (0.397–0.416) equals the key-blind ceiling: guessing the most frequent shown value scores 0.412, because values are drawn with replacement, and a random shown slot scores 0.344. No model shows evidence of binding keys to values (research/04).
- **The substrate is stable and trainable** (H1, partial): no divergence, ceiling on recall.
- **Information lives in phase, not amplitude.** Scrambling phase mid-sequence destroys recall in every oscillator model, while scaling amplitudes by 0.5–1.5 changes nothing. Model D is the telling case: its readout discards phase entirely, yet it still collapses. So the *dynamics* carry the information through relative phase, and the drop is not only a readout artifact. This is the strongest early signal for H3, though it does not yet show phase is better than what a GRU does. On binding, the scrambled scores (0.34–0.38) sit between the random-slot (0.344) and key-blind (0.412) levels. So the scramble damages the stored value histogram, not a binding.
- **No oscillatory advantage (H2)** on these tasks; nonlinearity (B vs C) and readout (C vs D vs E) made no measurable difference. Model B is linear time-invariant with a linear readout, so it can only compute additive (counting) rules. Its tie with the GRU shows that no model went beyond the additive regime.

## Limitations

Two easy or saturated tasks, three seeds, one budget, CPU only. The gates were correct as written; the task choice was the weak point, and the harder graded tasks of rev12.5 Stage 1 address it.
