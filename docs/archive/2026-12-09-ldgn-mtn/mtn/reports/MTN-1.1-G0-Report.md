# MTN 1.1 — Corrections & G0 Report

**Date:** 2026-12-08 · **Spec:** `mtn-v1.1.html` · **Tests:** `mtn-tests/` · **Package:** `mtn/` (standalone, no LDGN import)

## Outcome

The 1.1 document corrections are applied, the two test defects are fixed, and the standalone G0 reference implementation is built and green: **26/26 tests pass** (`py -m pytest mtn-tests/ -q`).

## Corrections applied (from review)

1. **Test prior mismatch fixed.** `test_mtn_v1.py` used `[.1,.15,.15,.2,.15,.15,.15,.1][0:7]` (sums to 1.05). Now uses the HTML prior `[.1,.15,.15,.2,.15,.15,.1]` with an explicit `sum == 1.0` assertion. Normalization no longer hides a wrong distribution.
2. **Unsupported claims removed.** §3.1 no longer asserts MTN "is a dagger category" or that reweighting "must be a semiring homomorphism." New text: Giry/Kleisli is background only; reweighting is not a Kleisli morphism; rollouts are defined by the explicit Feynman–Kac recursion; no homomorphism requirement imposed.
3. **Coset taxonomy corrected.** §5 taxonomy + table now state the affine-on-`Zₙ` rule precisely: uniform input → uniform on image coset; stays uniform on `Zₙ` only when `gcd(a,n)=1`; otherwise the descriptor shrinks to the proper coset/subgroup and repeated maps must respect it or closure is lost.
4. **Closed-form vs oracle split.** The single "exact distribution" test became two: `test_mod_closed_form_arithmetic` (five `(N,m)` fixtures, formula pinning only) and `test_mod_independent_enumerative_oracle` (brute-force enumeration, small N only: 10, 7, 1). The report no longer describes the large-N fixtures as oracle validation.
5. **Keyword tests downgraded where appropriate.** Structure tests remain keyword checks (appropriate for HTML); mathematical claims are now exercised by executable property tests in `test_g0_*.py` rather than string presence.

## G0 implementation (`mtn/`, stdlib only)

| Module | What it does |
|---|---|
| `measures/finite.py` | `FiniteMeasure`, `ZeroSupportError` — explicit weights, no silent mass loss |
| `measures/residue.py` | `UniformInterval(N,m)` + exact-rational residue histogram |
| `kernels/reference.py` | Stochastic validation, sub-stochastic deficit (cemetery), deterministic kernel |
| `transport/explicit.py` | Transport, aggregation, pushforward, marginalize, prune (reports δ) |
| `transport/compact.py` | Compact residue + O(1) query |
| `transport/registry.py` | Closure registry: E1 supported, everything else `NotImplementedError` |
| `lenses/fixed.py` | Log-sum-exp tilting; zero stays zero; zero-support raises |

## Test evidence (26 tests)

- **Document smoke (`test_mtn_v1.py`, 12 tests).** Sections, controls, script, a11y, 1.0-regression, three lab numerics. Structural only — not architecture qualification.
- **G0 mass (`test_g0_mass.py`).** Stochastic transport conserves mass (50 randomised cases); sub-stochastic deficit 0.25/0.8 accounted as cemetery mass; tilt normalises, zero stays zero; zero-support raises; prune reports δ; non-stochastic rows rejected.
- **E1 oracle (`test_g0_oracle.py`).** Small-N compact == brute-force enumeration (6 fixtures + 40 randomised); large-N (100003, 1000000) checked by algebraic identity only, explicitly not oracle; registry round-trip + unsupported-op rejection.
- **G0 properties (`test_g0_property.py`).** Deterministic pushforward, marginalization, transport→tilt composition (mass contract each step, tilt adds no support), temperature scale-equivalence.

## Gate status

- **G0 — qualified for the implemented scope:** mass conservation, deterministic transport, tilt, zero-support failure, E1 oracle agreement. ✓
- **G1–G5 — not started:** finite gradients (G1), A/B/C/C′/D arms (G2), compact cost crossover (G3), learned lens (G4), learned dispatch (G5). Learned potential is explicitly not built until G0 holds; MTN stays independent of LDGN.

## Next step

Proceed to G1 fixtures (finite gradients) and the E1 crossover benchmark per spec §11. Do not expand the architecture until those qualify.
