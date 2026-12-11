# UCA Rev8 Interim Report (living)

**Date:** 2026-12-09 · **Spec:** `uca-tests/unified-computational-architecture-rev8.md` (living draft) · **Preregistration:** `uca-tests/experiments/preregistration_rev8.json` (01:38 UTC) · **Raw:** `results/rev8_sealed.json`, `results/sweep_rev8_*.log`

## Verdict

The preregistered rev8 question failed cleanly, and an exact-mathematics alternative found during the run succeeded. Given only a target polynomial, a learned single-shot constructor reaches 0.33–0.43 on held-out structures and is about 2.5× *slower* than plain search. Backward construction by exact inversion reaches 1.00 at about 30× the speed of search, with no learning at all. The framework moves accordingly: construction becomes a UCA-Core operation, and learning is reserved for the choices inversion cannot make.

| Gate | Threshold | Sealed (seeds 20 / 21 / 22) | Verdict |
|---|---|---|---|
| R8-B4 learned construction from target only | ≥ 0.50, ≥ 10× uniform | 0.425 / 0.350 / 0.333 | **fail** |
| R8-REP relational vs MLP | ≥ +0.20 | +0.43 / +0.26 / +0.18 | **fail** (2/3) |
| R8-ECON learned + fallback faster than enumeration | speedup > 1 | 0.38× / 0.47× / 0.35× | **fail** |

## Findings

1. **Rev7's success depended on the supplied route.** With the expression tree removed, the same relational design drops from about 0.83 to about 0.37. In-distribution is equally low (0.30–0.55), so the problem is learnability of whole-derivation construction, not transfer. The MLP memorizes (1.0 in-distribution, ≤ 0.15 sealed).
2. **Neural inference is overhead at depth 2.** One forward pass (~0.6 ms) costs more than the entire forward search (~0.3 ms). With 58–67% of proposals failing and falling back, the learned arm can't win.
3. **Exact backward construction (`uca/backward.py`, exploratory).** Pick an outer step, compute the residual obligation exactly (G−x, G+x, x−G, G/x), and recurse.
   - Sealed tasks: 100%, 6–8 checks, 0.01 ms per task (30–33× faster than enumeration).
   - Chains: 100% at depth 3 (65 checks) and depth 4 (520 checks), against roughly 97k forward combinations at depth 3.
   - Limit: 88.6% on balanced trees, where G = A∘B with both sides composite.
4. **Fixed along the way:** goals equal to an input need the (x−x)+x construction, since there's no identity operation. The economics comparison was tightened after a smoke test and before the sealed run: the learned arm is charged one inference plus one check, not a full runtime episode.

## Disclosures

- The sealed operation pairs were evaluated in rev6 and rev7. The input representation (bare polynomial) and the benchmark are new.
- Backward construction was not preregistered. It has no trained parameters, so measuring it on the sealed tasks leaks nothing, but it is reported as exploratory.

## Next (R8b, to be preregistered before running)

A composite-split benchmark on balanced trees with three arms: backward construction alone (≈ 88.6% coverage), backward plus a learned split proposer, and forward search. The question is whether learning can earn its place on exactly the choices exact inversion cannot make. A parallel option is a factorization primitive in UCA-Core, which may close the gap without learning.
