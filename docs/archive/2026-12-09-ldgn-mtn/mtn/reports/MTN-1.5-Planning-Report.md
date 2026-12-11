# MTN 1.5 — Cost-Qualified Planning Report (1.4 frozen)

**Date:** 2026-12-08 · **Tests:** `mtn-tests/` (59 pass, +6 new)

## Outcome

Cost-qualified representation planning is implemented on the frozen 1.4 base: **59/59 pass**.

## What changed

- **Measured costs** (`mtn/costs/measured.py`): conversion vs enumeration timings on real ops; synthetic unit costs kept as labeled diagnostic fixtures. Regret helper `(C−C_oracle)/C_oracle`.
- **Procedural workloads** (`experiments/workload_gen.py`): seeded generation (length, break fraction), full/partial/online visibility regimes.
- **Oracle validation:** memoised DP value == independent product enumeration on 8 seeded length-6 workloads (`test_15_planning.py`).
- **Oracle-trained learning** (`lenses/value.py`): linear cost-to-go predictor fit to DP value targets (least squares, stdlib); value-guided depth-2 bounded search. E/F/G arms collapse to oracle-cost bounds with regret reported; per-step greedy training (1.4) is not re-used here.
- **Sparse factors** (`measures/sparse_factor.py`): parity support in 6 table entries (no 2^n joint); hard-zero assigns raise `KeyError` (no silent default).
- **README** now lists the 1.4-candidate report; 1.3 remains the frozen reference milestone.

## Honest scope

- Value predictor is linear over 5 hand features — expect bounded-regret, not oracle equality, on long sequences. No 5-dev/20-confirm protocol run yet; regret is reported per-workload.
- Sparse factor covers the parity case only; general factor-graph elimination is not implemented.
- No wall-clock end-to-end optimization claim: measured-cost checks establish ordering, not deployment speedups.
