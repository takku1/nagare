# UCA Rev6 Qualification Report

**Date:** 2026-12-08 · **Spec:** `uca-tests/unified-computational-architecture-rev6.md` · **Preregistration:** `uca-tests/experiments/preregistration.json` (written 23:08 UTC, before any rev6 run)

## Verdict

The runtime holds. Learned distributed coordination is real but below the preregistered bars. Of seven preregistered gates, four pass (P-INT, P-GEN, P-PROC, P-ECON), two fail (P-L3, P-COMM) and one passes with a caveat that weakens it (P-DIST). Rev7 should be driven by these misses, not by new scope.

| Gate | Threshold | Result | Verdict |
|---|---|---|---|
| P-INT runtime integrity | 0 violations / overruns / wrong certified | 0 in 3,593 tests incl. 30 adversarial-parameter seeds, 20k-episode fuzz | **pass** |
| P-GEN generator recall | 1.0 | 1.0 all seeds (precision 3.7%, branching 33) | **pass** |
| P-L3 learnability | held-out ≥ 0.50 and ≥ 10× controls, 3/3 | 0.417 / 0.458 / 0.392; ratio vs strongest control 8.3× / 13.9× / 3.9× | **fail** (absolute bar missed on 3/3; ratio missed on seeds 0 and 2) |
| P-COMM communication useful | ≥ +0.30 vs no-comm and shuffled, 3/3 | +0.22 / +0.22 / +0.18 (margin = split+comm − max(no-comm, shuffled), the conservative of the two) | **fail** (effect present, below margin) |
| P-DIST distributed vs central | ≥ +0.05 = advantage | +0.20 / +0.23 / +0.21 | **advantage, caveated** (see below) |
| P-PROC procedure generalization | 100% on 1,000 unseen inputs; caches rejected | 9/9 op pairs 100%; cache rejected | **pass** |
| P-ECON library economics | ≥ 1.25× success per charged unit, 3/3 | 2.31× / 4.71× / 3.86× | **pass** |
| P-OVH overhead gate | gated regret ≤ min(heuristic, learned) | carried from rev5 E5 (B 11.5%, gated 6.9%) | not rerun under rev6 seeds |

> **Erratum (2026-12-08, after review):** the first version of this report said the P-L3 ratio condition was met. The code computed it correctly (`run_fabric.py` verdicts: fail on all seeds); the prose was wrong. Corrected above.

## Coordination benchmark (Section 36), held-out compositions, 120 tasks per seed

| Condition | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Uniform proposer | 0.050 | 0.033 | 0.067 |
| Untrained fabric (L0) | 0.000 | 0.017 | 0.100 |
| Own sub-goal + comm (P-L3 arm) | 0.417 | 0.458 | 0.392 |
| **Split observations + comm** | **0.383** | **0.342** | **0.367** |
| Split, shuffled messages at eval | 0.167 | 0.125 | 0.183 |
| Split, no communication (retrained) | 0.133 | 0.067 | 0.167 |
| Central controller, full information | 0.183 | 0.108 | 0.158 |
| Oracle selector (upper bound) | 1.000 | 1.000 | 1.000 |
| Split + comm, in-distribution | 0.817 | 0.742 | 0.767 |

Counterfactual credit (split + comm), $D_i=R(A)-R(A_{\setminus i})$: t0 unit 0.27/0.28/0.23, out unit 0.38/0.34/0.37. Both units carry causal weight; neither is decorative.

Training cost: ~70–77k goal-blind search episodes per seed to collect ~340 distillation labels. That is charged training cost, not free supervision.

## What the numbers mean

- **Communication carries task information.** Shuffling messages at evaluation drops success by about half; removing the channel drops it further. The effect is consistent across seeds and causal by construction. It is smaller than the +0.30 we committed to.

- **Generalization is the bottleneck, not learning.** In-distribution success is 0.74–0.82; held-out compositions drop to ~0.37. The fabric learns the training compositions far better than it transfers them. That gap, not coordination, is what keeps P-L3 under 0.50.

- **The generator still does most of the work, and we can measure how much.** Oracle selection over generated candidates reaches 1.0, and uniform selection reaches 0.03–0.07. Learned selection closes about 35–45% of that gap on held-out tasks. This answers the "symbolic engine with a neural dispatcher" concern: the fabric is currently a learned selector over a generic generator. Units do not yet construct anything the generator could not enumerate.

## Caveats (read before citing any number)

1. **P-DIST is weaker than it looks.** The "central controller" is the same shared-parameter fabric with full observations and communication off. It is not an independently designed and tuned centralized model. It underperforms the split fabric, which most likely reflects this architecture handling the larger joint observation badly, not a genuine advantage of distribution. A proper central baseline (one model, one output per slot, same capacity, same training budget) is required before claiming H2.

2. **One held-out set was seen before the protocol run.** The torch fabric replaced the numpy fabric after one exploratory run on the task set that protocol seed 1 regenerates (`Random(1)`). Thresholds were not changed. Seeds 0 and 2 are clean and agree with seed 1.

3. **Scale.** Two units, three operations, two-level expressions. Nothing here speaks to 8–64 units, deeper compositions, or other task families.

4. **P-ECON uses a uniform searcher.** The library helps search, which is the claim tested. Whether a *trained* fabric benefits from library entries (H4 proper) is untested. Only 1–2 of 3 motifs were discovered per seed within budget.

## Runtime changes and bugs found

- **Creation conflict bug (fixed):** two overlays creating the same new block both published, and the second silently overwrote the first. Absence is now recorded as version 0 and revalidated at publish (Section 24). A regression test covers it.

- New contracts with tests: deterministic counter-keyed RNG and bit-identical replay; rejection does not shift other units' streams; zero message for an empty neighbourhood; observations independent of input values; read–write and write–write conflicts; aggregate budget with `BUDGET_DEFERRED`; runtime-side terminal check that the fabric cannot observe.

- Rev5 report discrepancy resolved: the safety control and the contrast control both use 200 uniform trials (`tests/test_goal_aware_contrast.py`, renamed from the BrainOS-specific name).

## Test totals

3,593 spec/rev5/rev6 tests pass (49 s). Wilderbeast conformance passes 16/16 and chilicrisp 12/12, both unchanged from rev5 with their earlier gaps still open.

## Recommended next steps (Rev7 inputs, in order)

1. Build a real central baseline and rerun P-DIST under a new preregistration ID.
2. Attack held-out generalization (compositional encoders, relational message content), then rerun P-L3/P-COMM. This needs a validation split from the training compositions, so held-out data is never used for tuning.
3. Train the fabric with the library in the generator to test H4 beyond search.
4. Scale units and depth (Section 29 sweep) only after 1–3.
5. UCA-Task (spec §41.1) stays deferred until a coordination gate passes.
