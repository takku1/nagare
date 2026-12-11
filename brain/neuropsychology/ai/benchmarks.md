# Phase B: clinical tests as Nagare benchmarks

Each test is used *together with* the lesion protocol (`dissociations.md`). None is implemented yet.

**NB1 Span vs delayed recall.**
- **Input:** a sequence of items; immediate probe vs probe after a filled delay.
- **Readout:** accuracy at both delays.
- **Patient signature:** amnesia spares immediate and impairs delayed; STM deficit the reverse.
- **Tests:** NP1, NP2, D1.

**NB2 Short-delay relational memory.**
- **Input:** item–position pairs; a change or no-change probe at lag 1–9.
- **Readout:** detection.
- **Patient signature:** binding-system lesions impair it even at lag 1.
- **Tests:** NP3: does relational content need S even over a few steps?

**NB3 Implicit vs explicit.**
- **Input:** study items, then (a) an explicit recognition probe and (b) a fragment-completion-like task in which a studied item speeds or biases processing.
- **Readout:** d′ for (a); a bias score for (b).
- **Patient signature:** an S-write lesion abolishes (a); a fast-weight bias may spare (b).
- **Tests:** NP4.

**NB4 Extinction.**
- **Input:** two items at opposite ring locations together vs one alone.
- **Readout:** report of each.
- **Patient signature:** weakening one side causes extinction only under competition.
- **Tests:** biased competition in entry.

**NB5 Blindsight analogue.**
- **Input:** the readout clamped from a region; the task requires a forced choice from a second, unclamped consumer.
- **Readout:** forced-choice accuracy vs report.
- **Patient signature:** forced choice above chance with report at chance.
- **Tests:** NP4, D5.

**NB6 WCST analogue.**
- **Input:** sort tokens by one of three features; the rule changes without warning after k correct.
- **Readout:** perseverative errors; categories completed.
- **Patient signature:** release lesion → perseveration while the rule stays decodable.
- **Tests:** NP6, NP7, D3.

**NB7 Goal neglect.**
- **Input:** an instruction token early in the episode; a later cue requires applying it.
- **Readout:** decodability of the instruction vs whether it is applied.
- **Patient signature:** decodable but not applied.
- **Tests:** NP6.

**NB8 Confabulation / currency.**
- **Input:** repeated episodes with the same keys but changing values; a probe asks for the *current* episode's value.
- **Readout:** intrusion rate of previous-episode values.
- **Patient signature:** without currency monitoring, intrusions are made with high confidence.
- **Tests:** NP9.

**NB9 Graded lesion curve.**
- **Input:** a battery (hold, bind, practised map).
- **Readout:** performance vs lesion fraction per task.
- **Patient signature:** hold degrades first (Jackson / Ribot ordering).
- **Tests:** NP12, D7.

Implement NB1 first. It needs only the existing `freeze_S` flag and the binding task with a filled delay, and it tests D1 directly on RDM-01 as it stands.

## Result: NB1 / D1 on RDM-01 (2026-12-10) [DEV]

- **Script:** `nagare/experiments/probes/nb1_amnesia.py` → `nagare/results/nb1_amnesia.jsonl`.
- **Setup:** 3 seeds × 2 arms, 1,000 training steps, 2 pairs, distractors before the query, n = 2000 per condition. Values are mean ± SD over seeds; chance = 0.125.

| Arm | Delay D | Intact | Amnesia (write off during study) | Write off always | Short-term wipe (z := 0 after study) | Wipe + amnesia |
|---|---|---|---|---|---|---|
| A3s | 0 | 0.973 ± 0.015 | **0.155 ± 0.026** | 0.157 | **0.848 ± 0.053** | 0.127 |
| A3s | 16 | 0.934 ± 0.027 | **0.152 ± 0.015** | 0.150 | **0.920 ± 0.033** | 0.127 |
| A2 | 0 | 0.917 ± 0.003 | 0.269 ± 0.023 | 0.165 | 0.782 ± 0.019 | 0.133 |
| A2 | 16 | 0.812 ± 0.009 | 0.240 ± 0.041 | 0.126 | 0.724 ± 0.016 | 0.130 |

**Observed:**

1. Wiping the fast state after study largely spares recall: A3s 0.92 vs 0.93 intact at D = 16. That is the K.F. side: bindings live in S.
2. Blocking the write during study abolishes recall *even at D = 0*. The H.M. side is **missing**: there is no immediate memory that survives the loss of storage.
3. For A3s the wipe costs about 12 points more at D = 0 than at D = 16. That suggests z makes a small contribution to immediate recall, or it is a transient from the abnormal z = 0 start state; this run does not separate the two.
4. In A2, the residue under amnesia (0.27) and the wipe cost both come almost entirely from the **last** pair. The cause is a one-step write lag: the last value is written at the first step after study, so it escapes the study-window lesion and is lost to the wipe. This is a boundary artifact, not holding.

**Reading.** RDM-01 shows a single dissociation (the wipe spares, amnesia abolishes), not a double one. This is exactly the "storage without presence" diagnosis, and it is stronger than the distractor-order result: even with zero delay, nothing is held outside S.

**Prediction for a Held Present arm.** It should supply the missing half: recall of up to K items spared under the amnesia lesion.
