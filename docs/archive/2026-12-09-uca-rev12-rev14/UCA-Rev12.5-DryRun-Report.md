# UCA rev12.5 dry-run report: what the instruments told us

Date: 2026-12-09. Spec: `uca-tests/unified-computational-architecture-rev12.5.md` §20. Script: `osc/experiments/dryrun_fabric.py`. Rows: `osc/results/dryrun_fabric_rows.jsonl`. One seed, 300 training steps, parameters matched at 7,223–7,298. **A dry run checks the instruments. Its numbers are leads for Stage 1, not evidence for any hypothesis.**

Models: A (GRU), Cf (= rev12 model C), G (activation + complex DFT), H (activation + edge products $z_i\bar z_j$), R (control: $\omega=0$, frozen). Tasks: delayed recall with delay 20 and 60, binding with 4 pairs. Interventions at mid-sequence: relative-phase randomization, amplitude scramble ×U[0.5,1.5], global rotation (one common angle), state reset, and random rewiring of the learned coupling values (acute, not retrained).

## Instruments: all working

| Instrument | Check |
|---|---|
| Models A, Cf, G, H, R | train and evaluate on all three tasks; R's frequency stays exactly 0 |
| Interventions | each changes behavior in the direction its definition predicts (below) |
| Rewiring | preserves coupling values, moves their positions |
| Diagnostics | energy, effective dimensionality, coherence computed on every run; no synchronization collapse |
| Unit tests | 24 pass (`osc/tests/`) |

## Accuracy (chance 0.125)

| Task | A | Cf | G | H | R |
|---|---|---|---|---|---|
| recall, delay 20 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| recall, delay 60 | **0.126** | 1.000 | 1.000 | 1.000 | 1.000 |
| binding, 4 pairs | 0.416 | 0.412 | 0.417 | 0.425 | 0.415 |

## Interventions on oscillator models (accuracy after the intervention)

| Task / model | Phase | Amplitude | Global rotation | Reset | Rewire |
|---|---|---|---|---|---|
| recall 20 / Cf | 0.138 | 1.000 | 0.336 | 0.114 | 0.114 |
| recall 20 / G | 0.148 | 1.000 | 0.280 | 0.114 | 0.126 |
| recall 20 / H | 0.143 | 1.000 | **0.958** | 0.111 | 0.126 |
| recall 20 / R | 0.129 | 1.000 | 0.305 | 0.130 | 0.130 |
| recall 60 / Cf | 0.131 | 1.000 | 0.361 | 0.134 | 0.130 |
| recall 60 / H | 0.152 | 0.999 | **0.737** | 0.126 | 0.000 |
| binding / Cf | 0.353 | 0.426 | 0.342 | 0.352 | 0.349 |

Diagnostics on final states: coherence 0.07–0.32 (no synchrony collapse); effective dimensionality 2.8–5.3 on recall and 9–15 on binding.

## What the dry run told us

1. **The harder recall grade separates the models; delay 20 did not.** At delay 60 and 300 steps, the GRU is at chance and every oscillator model is at ceiling. This is the first result where an oscillator beats the GRU. But it is one seed with short training, and the GRU solved delay 20 given 1,500 steps in the smoke test. Stage 1 must test it properly: several seeds, longer training, graded delays, and the time-to-learn curve as well as final accuracy.
2. **Rotation is not what helps** (later qualified: rev13 found ω = 0 trains unstably at delay 120, but forward Euler confounds rotation with growth; see UCA-Rev13-Geometry-Report.md). The ω = 0 control R matches Cf everywhere. Whatever lets oscillators hold information over 60 steps, it is not natural frequency. The likely mechanism is near-neutral, slowly decaying complex-linear memory (μ starts at 0), which a GRU has to learn. So a fair H2 test needs a second conventional baseline with the same neutral-memory initialization (for example a linear recurrent unit). Otherwise "oscillators win" may mean only "a better-initialized integrator wins".
3. **Information sits in phase (direction), not amplitude**, and this holds for R too. Per-unit phase randomization destroys recall in every oscillator model, while amplitude scaling does nothing. With ω = 0, "phase" is the direction of each unit's 2-D state, so H3 as written ("phase relationships carry information") is supported in the narrow sense that the state's angle carries it. Whether *oscillation* matters is a separate question, and on this evidence it does not yet.
4. **The global-rotation correction (rev12.5 §0.1) is confirmed.** Models that read absolute coordinates (Cf, G, R) lose accuracy under a common rotation. H, whose edge products are invariant to it, keeps 0.96 (delay 20) and 0.74 (delay 60). So the dynamics are close to rotation-equivariant, and H's readout uses relative phase. The remaining drop at delay 60 is the dynamics responding after the rotation.
5. **~~Learned topology matters (acute).~~ Withdrawn (research/03).** Our rewire() permuted *all* coupling entries. That moved the diagonal (self-coupling, so local dynamics changed), scrambled in/out strength and reciprocal pairs, and in model H changed which edges the readout reads. The drop to chance therefore doesn't isolate topology. Replacement nulls: diagonal fixed, within-row permutation, degree-preserving swaps, reciprocal pairs kept, readout edges frozen, and a size-matched non-topological perturbation.
6. **Reset sends recall to chance**, as it must, since the symbol arrives before the reset. This is a sanity check, not a finding.
7. **Binding is still uninformative.** Every model sits at 0.41–0.43, and interventions move it only to about 0.35. Stage 1 needs a graded binding task (fewer pairs first, then more) and a longer budget, or it should be replaced.

## Changes this implies for Stage 1 (proposed, not yet preregistered)

- Graded delays (20, 60, 120, 240) with learning curves, at least 3 seeds.
- Add a linear recurrent baseline with neutral initialization next to the GRU, so H2 compares oscillators with the best conventional memory, not the weakest.
- Report R in every comparison. If R keeps matching Cf, rename the substrate's claim from "oscillatory" to "complex-state recurrent" until a task shows rotation helps.
- Graded binding (2, 3, 4 pairs) with a longer budget.
- Keep H as the default relational readout. It is the only one robust to global rotation, as designed.

## Note on the "latent atom" framing

The picture of each primitive as a small state that moves, with information in the relations between primitives, fits what the instruments show: the state's direction carries the information, and $z_i\bar z_j$ makes the relations readable. The "observatory" idea maps onto the diagnostics already logged (energy, coherence, effective dimensionality) plus trajectory projections, and is a reasonable Stage-3 debugging tool. It stays a visualization, not evidence.
