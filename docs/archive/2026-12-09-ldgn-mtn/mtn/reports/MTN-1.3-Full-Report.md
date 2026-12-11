# MTN 1.3 — Full-Sequence Report (G0–G5)

**Date:** 2026-12-08 · **Spec:** `mtn-v1.3.html` · **Tests:** `mtn-tests/` (46 pass) · **Package:** `mtn/`

## Outcome

The full ordered sequence is implemented and green: **46/46 tests pass**.

## Sequence executed

| Stage | Deliverable | Evidence |
|---|---|---|
| E3 factorized | `measures/factorized.py` | Local maps preserve factorization; coupled → explicit `NotImplementedError` |
| Conversion sweep | `test_conversion_sweep.py` | Query O(1) << build O(N) at N=1e5, 1e6; small-N crossover noted |
| G2 arms | `experiments/aggregation.py` | A/B/C all normalise; B-vs-C isolates MAX-vs-SUM (0.429 vs 0.6); C′==C at zero potential |
| G4 lens | `lenses/learned.py` | Fixed-basis training beats zero potential on held-out NLL |
| G5 dispatch | `transport/dispatch.py` | Cost-model == oracle outputs; uses compact where fixed (always-explicit) cannot |
| Generalization | `test_generalization.py` | 25 unseen sizes + 15 unseen compositions match brute force |
| Crossover (G3) | measured | N=1M/m=24: 0.02 ms vs 95.27 ms (~4,693×), 4 ints vs 1M members |
| G1 gradients | `gradients.py` | Analytic vs finite differences, 4 places |

## Gate status (1.3, honest scope)

- G0–G5 each have passing reference-scope tests (46 total, incl. 12 doc-smoke).
- E2 is 2-D only; E3 covers local maps only; G4 uses one Gaussian basis; G5 is a cost-threshold rule (oracle-equivalent here, not truly learned).
- Mathematical validity ✓ · computational utility: demonstrated on E1/E2/E3 reference cases · architectural novelty: still not claimed beyond reference scopes.

## Next

Harder generalization (larger G4 bases, coupled E3 enumeration budget, multi-step conversion chains) or freeze and preregister the confirmation protocol (20 fresh seeds, Holm-corrected contrasts per spec §11).
