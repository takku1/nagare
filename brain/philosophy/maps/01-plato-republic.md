# 01 Plato — *Republic*, Book VII (the Cave)

Source: `raw/core/01-plato-republic-jowett.txt` (Jowett). Book VII opens at line ~18775. Jowett's introduction summarizes it at ~3709.

## Thesis

What a perceiver receives is a low-dimensional projection of a richer structure. Taking the projection for reality is the default state. Knowledge is the reorientation that infers the structure casting the shadows.

## Argument (reconstructed)

1. `[D]` The prisoners' only input is shadows: projections of objects they never see directly.
2. `[E]` A system trained only on projections will treat regularities among the projections as the whole of reality ("the truth would be literally nothing but the shadows").
3. `[C]` The projections are caused by objects with more structure than the projections show (puppets, the fire, then the sun).
4. `[E]` Turning toward the causes is painful and initially makes performance worse: the freed prisoner is dazzled and at first does worse at the old shadow-naming game.
5. `[C]` Therefore understanding means inferring the generating structure, not refining predictions on the projections.

The allegory also serves Plato's theory of Forms and his politics; this map extracts only the epistemology of perception.

## Mechanism

A **generative-model** reading: observations $o = g(s) + \text{noise}$, where $g$ is a lossy projection of latent state $s$. A shadow-only learner fits $p(o_{t+1} \mid o_{\le t})$. A "freed" learner fits $p(s)$ and $p(o \mid s)$ and can predict *new* projections (other angles, other lights), which the shadow learner cannot.

Premise 4 maps onto a known learning phenomenon: switching from a surface-statistics solution to a structured one costs performance at first (a loss bump, a U-shaped curve, "grokking"-like transitions).

## Modern descendants

Predictive processing and "controlled hallucination" (`../consciousness/01-theories/03-predictive-processing.md`); the Helmholtz–Bayesian line of perception as inference; latent-variable models (VAEs, world models).

## Bearing on Nagare / OIF

| Premise | Test | Prediction if it holds | What it would not show |
|---|---|---|---|
| 2: shadow learners stop at the surface | **binding beyond training**: trained on P ≤ 4, test at P = 6/8 (theory §8.1) | a medium that learned the latent rule (key → value association, arbitrary pairs) generalizes; a surface learner (memorized token statistics) does not | that the medium "understands" |
| 3–5: latent structure vs projection | **OIF P1–P2** (prediction error, mismatch response): violating a learned regularity produces a large $\varepsilon$ | error tracks the latent rule, not token frequency | |
| 4: reorientation costs performance first | log training curves for a performance dip before generalization appears | a transient dip at the phase where binding emerges | |

Already in hand [DEV]: Nagare's binding task is close to the cave setup. Each sequence presents arbitrary pairings the medium never saw before. Activity alone (A0) stays at the key-blind floor, which is "naming shadows", while the delta write (A2) reaches pair-correct 1.000 at P = 8. Generalization past the trained P is the untested part.

## Out of reach

The Forms themselves, the Good, and whether there is a final "sun". These are metaphysical claims with no mechanical counterpart.

## Anchors

- "To them, I said, the truth would be literally nothing but the shadows of the images." (`raw/core/01-plato-republic-jowett.txt:18817`)
- "underground den, which has a mouth open towards the light" (`:18775`)
