# MTN 1.5 — Confirmation Report (negative result)

**Date:** 2026-12-08 · **Spec:** `mtn-v1.5.html` · **Tests:** `mtn-tests/` (60 pass)

## Protocol (frozen)

5 development seeds (0–4) → 20 fresh confirmation seeds (100–119), length-8 workloads, break frequency 0.25. Value predictor fit on dev only; regret `(C−C_oracle)/C_oracle` per workload; means over confirmation.

## Measured outcome (2026-12-08)

| Policy | Mean regret |
|---|---|
| Learned cost-to-go + depth-2 search | **0.084** |
| Greedy measured-cost | **0.047** |
| Static rule | 0.823 |
| Always explicit | 1.723 |

**G5 not qualified.** The learned predictor trails greedy. The test asserts this ordering (`learned > greedy`) so a future improvement must move the number, not the narrative.

## Consequence

The planning problem is well-posed (oracle, costs, workloads, regret all executable) but the learner is not yet the solution. Next iteration should change the value architecture/features, not the protocol — see spec §10–§11 for the frozen comparison contract.
