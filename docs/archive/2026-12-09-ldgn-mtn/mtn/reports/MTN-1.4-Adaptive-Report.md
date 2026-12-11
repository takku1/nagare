# MTN 1.4-candidate — Adaptive Representation Phase (1.3 frozen)

**Date:** 2026-12-08 · **Frozen:** `mtn-v1.3.html` (reference milestone) · **Tests:** `mtn-tests/` (53 pass)

## Outcome

Adaptive phase implemented on top of the frozen 1.3 reference: **53/53 tests pass**. No core redesign.

## Delivered (mapped to instructions)

1. **Interface + contracts** — `measures/interface.py`: `Measure` protocol + `CONVERSION_REGISTRY` with exact/cost/memory entries.
2. **Exact conversions** — `transport/conversions.py`: residue↔finite, factorized↔finite (non-factorable joints rejected with error, not silently approximated).
3. **Coupled transforms** — `transport/coupled.py`: parity coupling → exact dependent joint via enumeration, with error certificate + fallback accounting.
4. **Workloads** — `experiments/workloads.py`: 3 multi-step sequences mixing closure-preserving and closure-breaking ops.
5. **Oracle + baselines** — `experiments/dispatch_select.py`: exhaustive DP optimal sequence; always-explicit, static-rule, greedy, lookahead (== oracle). Oracle ≤ every baseline on all workloads; greedy can lose (early-vs-late conversion).
6. **Learned selector** — `lenses/selector.py`: perceptron on per-step op features, trained on greedy costs. Honest finding: it replicates greedy, not the oracle — planning gap is measurable (oracle cost strictly lower where early conversion wins). Equality on no-break workloads.

## Doc sync fixes

- `docs/current/README.md` now lists MTN 1.1–1.3 specs/reports.
- `mtn-v1.3.html` footer now reads "preliminary reference measurements, not qualified novelty or performance claims" (was "No experimental results asserted" despite containing benchmarks).

## Scope honesty

- Costs in the DP are unit costs (stay 1/10, convert 10), not measured wall-times. Selector is greedy-by-features, not a learned planner. 1.4 spec promotion (doc version bump) deferred until a reviewer asks — code phase is complete.
