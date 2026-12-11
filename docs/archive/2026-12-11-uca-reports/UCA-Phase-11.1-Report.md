# UCA rev11, phase 11.1: structural lower bounds

Date: 2026-12-09. Code: `uca/bounds.py`, `synth.Constructor(bound=True)`. Runner: `uca-tests/experiments/phase11_1_bounds.py`. Rows: `results/p11_1_rows.jsonl`; summary: `results/p11_1_summary.json`; log: `results/p11_1.log`.

## Exit criterion (fixed in the spec before the run)

Zero layer-B admissibility violations against the reference optima: **pass** (`tests/contracts/bounds/`, 31 tests). Coverage includes every goal up to 4 tree operations, intermediate states, straight-line cost up to 4 operations, degree gain K=2 with positive controls, and bound composition.

## Descriptive comparison (no gates)

R8b fresh seeds 30–32, 400 tasks per seed, the R8b check cap, depth limit = generator ops + 1. Coverage here is found and exactly verified; the R8b op-budget acceptance is not applied.

| Pair | Tasks | Same result | Bound solves extra | Bound loses | Checks (bounded / unbounded) | Wall time (s, unbounded → bounded) |
|---|---|---|---|---|---|---|
| B vs B+bound | 1200 | 1194 | 6 | 0 | 0.985 | 13.5 → 13.7 |
| C vs C+bound | 1200 | 1199 | 1 | 0 | 0.969 | 93.5 → 90.8 |

| Arm | Coverage (all) | Coverage (balanced depth 3) | Mean checks | Prunes per task | Verifier failures | Optimal among solved |
|---|---|---|---|---|---|---|
| B | 0.820 | 0.407 | 4406 | – | 0 | 0.968 |
| B+bound | 0.825 | 0.407 | 4341 | 19.3 | 0 | 0.969 |
| C | 0.960 | 0.807 | 1940 | – | 0 | 0.980 |
| C+bound | 0.961 | 0.807 | 1879 | 3.3 | 0 | 0.980 |

## Reading

- The bound is sound in practice as well as in layer B: it never lost a task, and every changed result was an extra solve, from checks freed under the cap.
- The effect is small: 1.5–3% fewer checks, and a 3% wall-time gain on C that is within run-to-run noise (CPU timers tick at about 15.6 ms on Windows, so per-task CPU is not resolved). The depth form prunes only shallow iterative-deepening passes.
- It does nothing for balanced depth-3 goals, the coverage gap that 10.2 identified. That gap is a discovery problem, which is what 11.3 (additive proposers) targets.
- Limitations: one bound family (degree); the operation-count bounds are tested but not yet used to prune, because the search budgets depth, not operations; one machine, one run.

## Next

Phase 11.2, dominance-terminated search, can use the operation-count bounds against an incumbent (Section 2.4). Its exit criterion is lower returned cost at matched coverage.
