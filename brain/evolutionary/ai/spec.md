# Proposed spec: elaboration ladder (EL), the arm sequence and evaluation harness

**What it is.** A fixed sequence of Nagare arms, each adding one control layer, evaluated on one battery. This is the build and evaluation plan for the Held Present components.

| Rung | Arm | Adds | Spec source |
|---|---|---|---|
| L0 | A0 | reflexive recurrent medium, no S | existing |
| L1 | A2 / A3s | S storage (delta write, surprise modulators) | existing (RDM-01) |
| L2 | +RPB | retention–protention buffer | `../phenomenology/ai/spec.md` |
| L3 | +slots (latch) | K discrete latched slots with release | HP-D §HPM; `../cognitive-science/ai/spec.md` (cleanup) |
| L4 | +ρ (VoH) | value-of-holding entry + modulator split | `../affective/ai/spec.md` |
| L5 | +monitor | occupancy, currency, time-since | HP-D P5; NP9; PH6 |
| L6 | +CHS (optional) | continuous ring slots | `../comparative-cognition/ai/spec.md` |

**Battery** (fixed across rungs):
- NB1 (amnesia vs wipe);
- DB1 (A-not-B);
- B1 (retro-cue G4);
- AB2 (future need);
- chain(k);
- LB1 (agreement over distance);
- PSY-R readouts on every task.

## Smoke tests

1. **S1** Harness check: every rung runs the full battery end to end on one seed (no accuracy threshold).
2. **S2** Monotonicity check: for each capacity, rung L(n+1) ≥ L(n) − 2% on the capacities of earlier rungs (no regression), at 3 seeds.
3. **S3** Attribution: each rung's new capacity appears at that rung. For example, NB1 recall under amnesia at D ≤ w first appears at L2 and at long D first at L3; AB2 first rises at L4.

**Owner:** the Nagare agent. This document defines the order and the pass criteria.
