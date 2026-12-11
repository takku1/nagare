# UCA Rev7 Qualification Report

**Date:** 2026-12-09 · **Spec:** `uca-tests/unified-computational-architecture-rev7.md` · **Preregistration:** `uca-tests/experiments/preregistration_rev7.json` (00:22 UTC, before the sealed run) · **Raw:** `uca-tests/results/rev7_sealed.json`, `results/sweep_*.log`

## Verdict

Three of four preregistered gates pass on the sealed test; the fourth is mixed and leans central. Units with a factorized relational encoder learn held-out compositions in one shot (0.69–0.87), and communication causally carries the missing information (+0.44 to +0.58). A central relational model with the same encoder does as well or better, so **distribution adds nothing at this scale; the encoder does the work.**

| Gate | Threshold | Seeds 10 / 11 / 12 | Verdict |
|---|---|---|---|
| P7-L3 learnability (single-shot) | ≥ 0.50 and ≥ 10× strongest control | 0.867 / 0.692 / 0.808 (controls ≤ 0.042; ratios 87× / 42× / 19×) | **pass** |
| P7-COMM communication | split+comm − max(no-comm, shuffled) ≥ 0.30 | +0.58 / +0.44 / +0.51 | **pass** |
| P7-DIST vs best of C1, C2 | +0.05 advantage; ±0.05 non-inferior | 0.00 / −0.12 / 0.00 vs C2 | **mixed** (non-inferior, inferior, non-inferior) |
| P7-ENC F1 vs F0 (rev6 GRU) | ≥ +0.20 | +0.79 / +0.66 / +0.78 | **pass** |

## Sealed test (held-out operation pairs, fresh instances, 120 tasks per seed, single-shot)

| Condition | Seed 10 | Seed 11 | Seed 12 |
|---|---|---|---|
| Uniform proposer | 0.000 | 0.017 | 0.042 |
| Untrained F1 | 0.000 | 0.000 | 0.000 |
| **F1 distributed, split + communication** | **0.867** | **0.692** | **0.808** |
| … same, 6 steps | 0.867 | 0.692 | 0.808 |
| … same, rotating arbitration | 0.867 | 0.692 | 0.808 |
| … same, shuffled messages | 0.292 | 0.250 | 0.300 |
| F1 split, no communication (retrained) | 0.000 | 0.017 | 0.083 |
| **C2 central relational (same encoder, 4,625 params)** | **0.867** | **0.808** | **0.808** |
| C1 central MLP (7,264 params) | 0.000 | 0.267 | 0.017 |
| F0 rev6 GRU fabric, contract labels | 0.075 | 0.033 | 0.033 |
| Deterministic routing reference (reported, added after prereg) | 1.000 | 1.000 | 1.000 |

Counterfactual credit: removing either unit removes every success (D = 0.87/0.69/0.81 for both units). Both are necessary; this level of attribution cannot separate them further.

## What changed between rev6 and rev7, and what each change bought

| Change | Effect (evidence) |
|---|---|
| Single-shot metric | Removes pass@k inflation: rev6 F0 went 0.37 → 0.73 from 2 to 6 steps. F1's 2-step and 6-step results are identical, so its success is not repeated guessing. |
| Contract-consistent labels | In-distribution 0.75 → 1.0 (validation). They alone do **not** buy generalization: C1 and F0 trained on the same labels still memorize (≤ 0.27 sealed). |
| Factorized relational encoder (F1) | Validation 0.00–0.06 → 0.29–0.99 for split units; sealed +0.66 to +0.79 over F0. **This is the main result.** |
| Rotating arbitration | No effect here (two units write disjoint slots). Fixed order created no artefact at this scale. |

## Where the competence comes from (spec §50)

- **Contracts plus generator** solve 100% with a fixed rule (the routing reference). The learned system's job is to recover that rule from typed tokens. It does so for unseen operation pairs 69–87% of the time, which is real compositional learning at capability levels 1–2. It is not decomposition: obligations are authored, so H5 / level 3 is untested.

- **Communication** carries information the receiving unit lacks. Shuffled messages drop success to 0.25–0.30, and that residual is what a unit gets right from its own tokens alone.

- **Distribution** contributes nothing measurable. With equal information, one relational model matches or beats two communicating units.

## Caveats

1. **The sealed operation pairs were evaluated, not tuned, in rev6.** Rev7 selection never touched them, and the instances are fresh.
2. **Validation variance is large** (one F1 fold 0.29, another 0.99). The selected config wins on mean validation, but optimization is unstable. Seed 11's 0.69 reflects this.
3. **C3 (central recurrent) was not run.** It enters the next preregistration, tuned on validation. The routing reference was added after preregistration and is not a gate.
4. **Scale is still two obligations, three operations, depth 2.** Nothing here speaks to depth transfer (§49) or more units.

## Decision

Per the agreed rule (move away from distribution if the data shows it), rev8 should:

1. Make the **central relational encoder** the default fabric (F1 in one model) and carry the contract-label convention and single-shot protocol forward.
2. Keep H2 only as a narrow, separately preregistered hypothesis for conditions where distribution could plausibly win: many obligations, information that is expensive to centralize, or communication with a cost.
3. Next experiments, in order: depth transfer (§49) with the central relational model; C3 baseline; F1 + procedure library in the candidate space (H4 with a trained model); obligation-information ablation (how much competence the authored contracts supply), then endogenous decomposition (H5).

## Tests

3,600 tests pass (39 s), including new rev7 tests: arbitration reproducibility and fairness, enumeration soundness and obligation-contract labels. The runtime creation-conflict fix from rev6 holds.
