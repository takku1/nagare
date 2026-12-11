# Scorecard: rev15 against the functional principles of nervous systems

The starting note listed 22 functions with a 0–4 scale, but the scores were lost when it was pasted. This is a rebuilt scorecard, each score justified from the rev15 spec and evidence ledger. These are **architecture assessments, not measured biological similarity**.

**Scale:** 0 absent · 1 conceptual or staged · 2 partially specified · 3 working development mechanism · 4 strong current mechanism on limited tasks.

| # | Function | Score | Basis in rev15 | Where it is addressed here |
|---|---|---|---|---|
| 1 | persistent dynamical state | **4** | near-neutral exact-rotation integrator; recall120 at ceiling (E5, E6) | — |
| 2 | geometric representation | **4** | phasor codes, information in direction not modulus (E6, E10) | M01 |
| 3 | associative memory | **4** | bind-write + unbind readout, binding4 ≈ 0.997 (E10); but the operator, not the substrate, carries it (E20–E23) | `02-model-families/03` |
| 4 | recurrent information processing | **3** | recurrence works but core tasks do not exercise it (E23) | M01, M08 |
| 5 | context-dependent gating | **3** | state gate G1 solves role-conflict (E22); query drift under distractors (E24) | M01, M03 |
| 6 | multiple timescales | **2** | fast / medium / slow updates declared (§7.1); only fast and medium exist | `04-reference/timescales.md` |
| 7 | collective attractor computation | **1** | A-COUP matches GX (E23): no evidence the units act collectively | M08, `02-model-families/03` |
| 8 | functional specialization | **1** | must be shown by intervention (§14); Stage 3 | M08 |
| 9 | activity-dependent plasticity | **1** | §7.2 Hebbian trace for edge growth, staged | M05, M06 |
| 10 | excitatory/inhibitory regulation | **0** | no E/I distinction; saturation $-\beta\lvert z\rvert^2$ is per unit | M02 |
| 11 | structural plasticity | **1** | §7.2 edge replacement, Stage 2 | M06 |
| 12 | homeostatic regulation | **1** | §5.6 monitors and guards, imposed externally; the plasticity guard reverts changes | M02 |
| 13 | neuromodulatory fields | **0** | none; the gates are input-specific, not diffuse | M04 |
| 14 | receptor-dependent response | **0** | none | M04 |
| 15 | short-term synaptic dynamics | **0** | coupling $C$ is static within a sequence | M03 |
| 16 | dendritic computation | **0** | one complex number per unit, no compartments | M10 |
| 17 | continuous local learning | **0** | all learning is offline backprop | M05 |
| 18 | metabolic / resource regulation | **1** | resource penalties $\lambda_c,\lambda_m,\lambda_s$ and ledger declared (§7.1); not internal to the fabric | M11 |
| 19 | memory consolidation | **1** | §7.4 consolidation registry, Stage 4 | M09 |
| 20 | closed-loop environmental adaptation | **1** | §2 organism track, Stage 3+ | M07 |
| 21 | endogenous cognition | **1** | $K_{\text{think}}$ input-free steps (§5.1), Stage 3 latent rehearsal | M07, M09 |
| 22 | recursive self-representation | **1** | re-entrant query §5.8 (Stage 3); H9/H10 stated, not built | — |

## Reading

- **Strong (3–4):** the electrical and representational layer: persistent state, geometric codes, binding, gating. This is where all rev15 evidence sits.
- **Weak (0–1):** every regulatory, adaptive and developmental layer. Eight functions score 0.
- **The honest caveat on the strong rows:** E20–E23 show that binding and composition do not need the fabric's dynamics, coupling or rotation. A score of 4 on rows 1–3 credits the *architecture*, not the oscillator substrate.

## What would move a score

A score moves only on evidence, using rev15's own labels: 2 → 3 needs a [DEV] mechanism that beats its matched control; 3 → 4 needs an [OBS] result under §12 statistics. The experiment for each row is in `06-roadmap/experiment-backlog.md` (planned).
