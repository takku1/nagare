# Phase B: failure modes of regulation as parameter regimes

Computational psychiatry turns disorders into parameter regimes. For the Held Present Machine this gives a **map of failure modes**: each is a setting of HPM parameters, testable in Nagare.

| # | Failure mode | Human analogue | HPM parameter regime | Predicted behaviour |
|---|---|---|---|---|
| FM1 | **Over-open gate** | mania (Kraepelin [V]); ADHD | entry threshold τ ↓; salience weight in e ↑; ρ ignored | high intrusion of distractors; fast slot turnover; G4 fails; good novelty detection |
| FM2 | **Stuck latch** | rumination; OCD; perseveration | release probability r ↓; attractor depth ↑ | perseverative errors after switches (DB2/NB6); stale content; poor AB4 reset |
| FM3 | **Under-supply / slow entry** | depressive retardation (Kraepelin [V]) | gate gain ↓; entry latency ↑; ρ scaled down (low value) | slots under-filled; slow settle times; low accuracy under time pressure |
| FM4 | **Shallow attractors** | schizophrenia (NMDA hypofunction) | slot recurrence ↓ (soft latch, Corollary 3) | leaky holding; random jumps between held contents; noise-driven swaps |
| FM5 | **Mis-set precision (too high on input)** | psychosis (weak priors); autism | input reliability gain ↑ vs prior | fewer contextual biases; over-learning noise; unstable S |
| FM6 | **Mis-set precision (too high on prior)** | hallucinations | prior weight ↑ | false "detections" consistent with held expectations |
| FM7 | **Integration failure** | Bleuler's Spaltung [V]; disconnection | long-range coupling ↓ | slots hold local content without one resultant; U ↓; cross-region use fails (NP10) |
| FM8 | **Value blunting** | anhedonia | ρ's reward sensitivity ↓ | holds by salience, not value (reverts toward P2 behaviour) |
| FM9 | **Monitor failure** | anosognosia, confabulation (from `neuropsychology/`) | currency or occupancy monitor off | confident stale answers; overwrites |
| FM10 | **Volatility overestimation** | autism (Lawson et al.); anxiety | reset threshold κ ↓ | releases too often; cannot keep stable holds |

## Principles

| # | Principle | Consequence for the design |
|---|---|---|
| CP-1 | Disorders are regimes of the same control parameters, not broken modules | every HPM parameter has two failure directions; a healthy setting lies between them (inverted U) |
| CP-2 | Gate openness trades distractibility against flexibility | there is an optimal τ for a given environment volatility; FM1 and FM2 are its two extremes |
| CP-3 | Release has its own failure modes | release must be learned or controlled; it is not a by-product of entry |
| CP-4 | Attractor depth trades stability against switchability | latches need tunable depth, not maximal depth |
| CP-5 | Precision weighting is a separate axis from gating | input reliability (ACh-like) and prior weight are independent knobs |
| CP-6 | Integration failure is distinct from holding failure | U (integration) and holding are separately measurable and separately breakable |
