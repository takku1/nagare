# 08 Kant — *Critique of Pure Reason*: Transcendental Aesthetic and Analytic (B-Deduction)

Source: `raw/core/08-kant-critique-pure-reason-meiklejohn.txt` (Meiklejohn, mainly the 1787 B edition). "The 'I think' must accompany all my representations" at line 4226; the transcendental unity of apperception at 4404; "Thoughts without content are void" at 2996.

**Edition note.** The famous "threefold synthesis" (apprehension, reproduction, recognition) belongs to the 1781 **A**-edition Deduction, which this translation does not contain. The B-text keeps the synthesis of apprehension (around line 4868) and reproductive imagination (4456, 4691). The map uses the threefold synthesis as a standard reading and marks where it rests on the A-text.

## Thesis

Experience is not passively received. The mind contributes **forms** (space and time) and **concepts** (categories such as cause) that make experience possible at all. All representations must be capable of belonging to one self-consciousness, and this unity is what makes them representations of objects.

## Argument (reconstructed)

**Transcendental Aesthetic**
1. `[C]` Space and time cannot be derived from experience, because any experience of outer objects already presupposes them.
2. `[C]` So space and time are a priori forms of intuition: the structure the mind imposes on whatever it receives.

**Analytic: concepts and intuition**
3. `[C]` "Thoughts without content are void; intuitions without conceptions, blind." Knowledge needs both sensory input and conceptual structure.
4. `[C]` Hume was right that causal necessity is not found in perceptions. But without the category of cause, there could be no objective time-order of events at all (Second Analogy). So cause is a condition of experience, not a habit.

**Deduction and apperception**
5. `[C]` "The 'I think' must accompany all my representations", or something would be represented in me that could not be thought, i.e. would be nothing to me.
6. `[C]` Therefore all representations must be combinable in one consciousness: the **transcendental unity of apperception**.
7. `[C]` Combination (synthesis) is an act of the understanding, not given by the senses. Through it the manifold of intuition is united into the concept of an object.
8. `[E]`, on the A-reading: synthesis has three stages. **Apprehension** runs through the manifold. **Reproduction** in imagination holds earlier parts while later ones arrive. **Recognition** in a concept identifies the reproduced parts as one and the same.

## Mechanism

| Kant | Computational counterpart |
|---|---|
| forms of intuition | **inductive biases / priors** built into the architecture (spatial locality, temporal order) |
| categories | structural priors on how representations combine (causal, part–whole) |
| concepts + intuitions | top-down model + bottom-up data (PP); either alone fails |
| synthesis of apprehension | sequential intake of input |
| **synthesis of reproduction** | **holding earlier items active while new input arrives**, without which "I could never obtain a whole representation" |
| synthesis of recognition | re-identifying held items as the same: clean-up into a stable code |
| unity of apperception | **integration**: every representation can be related to every other within one system |

## Modern descendants

Inductive bias and architecture as prior; predictive processing (top-down priors); IIT's integration and GWT's global availability (unity of apperception); Helmholtz's unconscious inference; Strawson's "descriptive metaphysics".

## Bearing on Nagare / OIF

This is the map with the most direct bearing on the current Nagare bottleneck.

| Premise | In Nagare | Test | Status |
|---|---|---|---|
| 2: imposed form | the ring graph imposes spatial locality, and the step dynamics impose temporal order: built-in "forms" (theory §4.3 requires locality) | compare ring vs small-world vs dense at matched degree: which priors help which tasks (OIF §12, proposal 2) | partly run: dense arm exists |
| 8: **reproduction** | holding the retrieved value while distractors arrive = **OIF G4** | distractors before vs after the query | **fails** [DEV]: 0.991 before, 0.50 after. In Kant's terms Nagare has apprehension and storage but no reproduction of retrieved content |
| 8: recognition | clean-up of a held item into its stable code = basins (theory §4.4) | basin test; OIF K3 | untested |
| 6: unity of apperception | can every held item be related to every other in one system? | **OIF I1** (integration margin) and **G1** (broadcast map) | untested |
| 3: concepts + intuitions | top-down prediction $\hat d$ combined with bottom-up drive $d$ in the error $\varepsilon$ | ablate prediction (freeze $S$) vs ablate input (think steps): each alone fails | partly by design |

The Kant reading sharpens Stage 02: what fails is not memory (Nagare has it) but the **holding stage of synthesis**, which turns sequential intake into one whole. Remedies (a)–(c) in OIF §10 are three candidate mechanisms for reproduction.

## Out of reach

The transcendental question itself (how synthetic a priori knowledge is possible); things-in-themselves; whether the unity of apperception is a condition of *experience* rather than of integrated processing.

## Anchors

- "The “I think” must accompany all my representations, for otherwise something would be represented in me which could not be thought" (`raw/core/08-kant-critique-pure-reason-meiklejohn.txt:4226-4227`)
- "It is by means of the transcendental unity of apperception that all the manifold, given in an intuition is united into a conception of the object." (`:4404-4406`)
- "Thoughts without content are void; intuitions without conceptions, blind." (`:2996-2997`)
- "by the term synthesis of apprehension I understand the …" (`:4868`); "reproductive imagination" (`:4456`)
