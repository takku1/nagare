# MTN 1.2 — G1 + G3 Report

**Date:** 2026-12-08 · **Spec:** `mtn-v1.2.html` · **Tests:** `mtn-tests/` (32 pass) · **Package:** `mtn/`

## Outcome

G1 and G3 fixtures are implemented and the spec is promoted to 1.2: **32/32 tests pass**.

## What was added

- **G1 (`mtn/gradients.py`, `test_g1_gradients.py`).** Analytic tilt gradient `∂log μ'/∂θ = (∂f/∂θ − E[∂f/∂θ])/T` vs central finite differences on a 3-state support — matches to 4 places. First attempt failed because the probe perturbed scores directly instead of via θ; the harness now moves scores as `score + ε·∂f/∂θ`.
- **E1 composition (`mtn/transport/composition.py`, `test_g3_composition.py`).** Residue-of-residue matches brute force; affine-on-`Zₙ` coset shrink verified (`gcd(2,6)` → size-3 coset; bijective case stays uniform on `Zₙ`).
- **E2 (`mtn/measures/gaussian.py`).** 2-D Gaussian affine `N(Am+b, AΣAᵀ)` + linear tilt `mean += Σv/T`, covariance preserved — closed-form unit checks pass.
- **Crossover benchmark (measured).** N=1,000,000, m=24: compact `0.02 ms` vs enumeration `95.27 ms` (~4,693×), 4 integers vs 1,000,000 members. Materialization is O(m); no universal threshold claimed.
- **1.2 spec.** `mtn-v1.2.html` adds composition/crossover/E2/adaptive-selection subsection (`r* = argmin C_convert+C_execute+C_storage` s.t. `d ≤ ε`, proposed-not-implemented) and updates gate status. 1.0/1.1 frozen with regression tests.

## Still not established

Utility/novelty: adaptive dispatch is unimplemented (G5), learned lens unstarted (G4), arms unrun (G2). Next: E3 factorized transport + conversion-cost sweep.
