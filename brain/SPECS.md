# brain/ proposed AI specs: smoke-test index

Each `brain/<discipline>/ai/spec.md` proposes one component or harness, with smoke tests that can run on their own. Run them **individually**, in the order below.

**How to read the "Owner" column:**
- **"standalone"** means NumPy or a toy model with no Nagare dependency. Any agent can run it.
- **"Nagare"** steps belong to the Nagare testing agent.

**Status:** every spec is v0.1, proposed, and none has been run yet. NB1 is the one exception: a hand-built lesion probe that has been run (results in `neuropsychology/ai/benchmarks.md`).

## Recommended run order

Harnesses first, then components bottom-up, following the elaboration ladder in `evolutionary/ai/spec.md`.

| # | Spec | Directory | What it is | Smoke tests | Standalone | Nagare | Proposed file |
|---|---|---|---|---|---|---|---|
| 1 | **CWM** | cognitive-psychology | WM task generators (retro-cue G4, DMS, PI, change detection, serial) | S1 reference solver; S2 oracle signatures; S3 RDM-01 replication | S1–S2 | S3–S4 | `nagare/rdm/tasks_cwm.py` |
| 2 | **LPH** | neuropsychology | lesion protocol harness + Crawford–Garthwaite dissociation calls | S1 statistics vs published examples; S2 planted dissociation; S3 null control; S4 reproduce NB1 | S1–S3 | S4 | `nagare/analysis/lesion.py` |
| 3 | **PSY-R** | psychophysics | readout layer: d′, criterion, meta-d′, M-ratio, EZ-diffusion | S1–S4 (see spec) | yes | — | see spec |
| 4 | **CL** | embodied | closed-loop env harness (occlude, look, contingency, marker) | S1 determinism; S2 oracle policies; S3 random baseline | S1–S3 | S4 | `nagare/rdm/envs.py` |
| 5 | **HPM-RS** | computational-psychiatry | standalone HPM regime simulator (FM1–FM10) | S1 healthy θ\*; S2 regime signatures; S3 double dissociations; S4 parameter recovery | yes | — | `nagare/experiments/heldpresent/hpm_regimes.py` |
| 6 | **RPB** | phenomenology | retention–protention buffer (delay line / Laplace memory) | S1 age and order; S2 log-scale Weber; S3 postdictive revision | S1–S3 | S4 (NB1 + RPB) | `nagare/experiments/heldpresent/rpb_smoke.py` |
| 7 | **VSA-slot** | cognitive-science | bind–hold–cleanup slot; capacity law N ≈ d/(2 ln(M/ε)) | see spec | yes | yes | see spec |
| 8 | **OBE** | gestalt | organization-before-entry grouping + the U measure | S1 planted groups; S2 cue additivity; S3 capacity in groups | S1–S3 | S4 | `nagare/experiments/heldpresent/obe_smoke.py` |
| 9 | **CHS** | comparative-cognition | ring-attractor continuous slot | see spec | yes | yes | see spec |
| 10 | **VoH-ρ** | affective | value-of-holding relevance head + modulator split | see spec | yes | yes | see spec |
| 11 | **SG-G4** | psycholinguistics | synthetic-grammar holding suite | see spec | generator | yes | see spec |
| 12 | **CUR** | developmental | curriculum runner C0–C7 + A-not-B critical delay Δ\* | S1 generator; S2 leaky / latch oracles; S3 curriculum mechanics | S1–S3 | S4 | `nagare/rdm/curriculum.py` |
| 13 | **EL** | evolutionary | elaboration ladder L0–L6: arm order + fixed battery | S1 harness; S2 no regression; S3 attribution | — | S1–S3 | (plan) |

## Dependencies

```
CWM, LPH, PSY-R, CL ──► (harnesses: every later test uses them)
HPM-RS ─► standalone reference for regimes (no Nagare)
RPB ─► VSA-slot / CHS ─► OBE ─► VoH-ρ ─► monitor          (component ladder = EL rungs L2–L6)
SG-G4, CUR ─► batteries and training schedules that run over the ladder
EL ─► the integrating plan: each rung runs the fixed battery
```

## First runs that discriminate most

1. **RPB S4:** NB1 + retention buffer. It tests whether retention restores recall under amnesia at D ≤ w. This is the cheapest follow-up to a result we already have.
2. **HPM-RS S2:** it checks that each HPM parameter's two failure directions show up, before any Nagare build.
3. **LPH S3:** the null control. Lesion dissociations in one homogeneous network must not appear at false-positive rates (Bullinaria & Chater).
