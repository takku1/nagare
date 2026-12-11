# UCA R8b Replay Report (rev10 phase 10.1)

**Date:** 2026-12-09. **Spec:** `uca-tests/unified-computational-architecture-rev10.md`. **Rows:** `uca-tests/results/r8b_rows.jsonl` (8,400). **Summary:** `uca-tests/results/r8b_replay.json`. **Code hash:** `37a11385c1b23be22674adc5cfc414e7b7a9c2882777b9917ab04033cc64fa24`.

## What this run is

The sealed R8b run (preregistered 2026-12-09) kept no per-task rows, did not enforce the registered op-budget acceptance (`ops ≤ gen_ops`), and failed R8b-INT because of a verifier bug: float coercion for values in [2^63, 2^64). This replay reruns the same seeds (30–32) and tasks under the Section 7 runner. It writes one row per task, computes gates from those rows with the tested `uca.lab.analysis.gates_r8b`, and uses the corrected exact verifier.

**Deviations from the registration, disclosed:**
1. The verifier was fixed after the sealed run.
2. The op-budget acceptance is now actually enforced.
3. Arm F (bidirectional + learned) was skipped for memory reasons; no gate depends on it.
4. The matched-heuristic gate (MATCHED: E vs Hc) was added after the sealed run and is reported as non-registered.

This is a correction of a sealed run, not a fresh sealed test.

## Gates

| Gate | Seeds 30 / 31 / 32 | Result | Change from sealed run |
|---|---|---|---|
| R8b-Q (backward completes chains) | ✓ ✓ ✓ | pass | same |
| R8b-MATH (factorization ≥ backward + 0.05, non-chain) | ✓ ✓ ✓ | pass | same |
| R8b-LEARN (learned ≥ factorization coverage, ≤ 0.8× its checks, ≤ 0.9× H's checks) | ✓ ✗ ✓ | **fail** | was pass |
| R8b-ECON (learned wall time ≤ factorization) | ✓ ✓ ✓ | pass | same |
| R8b-INT (zero verifier failures) | ✓ ✓ ✓ | **pass** | was fail (verifier bug) |
| MATCHED, non-registered (learned ≥ Hc coverage, ≤ 0.9× Hc checks) | ✗ ✗ ✗ | fail | same conclusion |

## Held-out coverage (n = 250 per seed and arm, op budget enforced)

| Arm | Seed 30 | Seed 31 | Seed 32 | Mean checks | Over budget |
|---|---|---|---|---|---|
| A forward enumeration | 0.520 | 0.456 | 0.544 | 11.0k–12.3k | 0 |
| B backward only | 0.736 | 0.724 | 0.736 | 6.1k–6.9k | 1–4 |
| C backward + factorization | 0.920 | 0.924 | 0.924 | 2.6k–2.8k | 3–6 |
| D bidirectional | 0.836 | 0.792 | 0.812 | 4.1k–5.3k | 0–2 |
| H heuristic on D | 0.816 | 0.776 | 0.796 | 3.2k–4.2k | 4–7 |
| Hc heuristic on C | 0.928 | 0.936 | 0.924 | 1.8k–2.0k | 3–6 |
| E learned on C | 0.924 | **0.888** | 0.924 | 1.8k–1.9k | 4–**18** |

Verifier failures: 0 in every arm and seed.

## Findings

1. **The verifier fix is confirmed.** INT passes. Every construction the old verifier rejected was correct.
2. **Factorization stays the default (C1).** C beats B by 0.18–0.20 and D by 0.08–0.13 on every seed, with fewer checks.
3. **Learned ordering finds longer derivations.** On seed 31 it returned 18 exact derivations above the op budget, against 5 for factorization alone, so LEARN fails as registered. The ordering saves checks by settling for less economical programs. This is a direct instance of amendment A4: winning objective (i), cost to the first solution, while losing objective (ii), economy of the result.
4. **No learned advantage over the matched heuristic (C2 confirmed).** Hc matches or beats E on coverage on every seed, while E uses 0.96–1.03× Hc's checks. Hc has no training cost; E's ranker cost 2.7×10^6 checks per seed to train. E and Hc have the fewest checks of any arm.

## Consequences for rev10

- The ledger's pending row is closed and C2 is confirmed (Section 9). Phase 10.1 is done (Section 12).
- Next is phase 10.2: an exhaustive small-domain reference solver. The over-budget finding shows the generator's op count is only a proxy for optimal cost; true optima are needed before bounds (10.3) and total-cost comparisons (10.4).

## Addendum: true optima (phase 10.2, descriptive)

`uca/reference.py` computes the exact minimum tree cost V* of every R8b task (a complete table to 5 ops plus an exact split query to 7). It is qualified by 10 tests: differential against `synth` and sympy, brute force without dedup, split query against the table, and metamorphic renaming. Results are in `uca-tests/results/r8b_optimality.json`. Nothing was preregistered and no gate depends on this.

- **The op budget was loose.** V* is below the generator's op count on 24% of chains, 44% of irregular, 53% of shared and 62% of balanced depth-3 tasks.
- **Searches return near-optimal programs.** Solved held-out tasks are optimal 91–100% of the time, with a mean excess of at most 0.17 ops. The worst case is learned ordering on seed 31 (0.91 optimal, +0.17 ops), which fits finding 3.
- **The remaining gap is coverage, not economy.** C, Hc and E solve 0.94–0.96 of held-out tasks exactly. The unsolved 4–6% are the target for phase 10.5 (additive decomposition).
- **The spec's degree bound was corrected.** Under tree cost, V* ≥ deg − 1 (the leaf count). The ⌈log₂ d⌉ bound in amendment A2 holds only for straight-line programs with sharing.
