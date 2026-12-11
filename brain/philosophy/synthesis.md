# Synthesis: what the canon reduces to, and what Nagare can test

Cross-reading of the 12 argument maps in `maps/`. Interpretive throughout. Every claim about a text points to its map, where the quotes are verified.

## 1. Six recurring mechanisms

Strip the metaphysics and the canon keeps returning to six mechanical claims.

| # | Mechanism | Who states it | Modern form | OIF / Nagare handle |
|---|---|---|---|---|
| M1 | **Association by contiguity, refined by prediction** | Locke (ch. 33), Hume (contiguity, custom), James (habit paths), Bergson (habit-memory); extended: Hobbes, Hartley | Hebb → delta rule / Rescorla–Wagner | the write rule itself; P1, P2; binding [DEV 1.000] |
| M2 | **Holding the earlier while the later arrives** | Kant (synthesis of reproduction), James (specious present), Bergson (duration contracts the past); extended: Augustine XI | working memory; temporal integration window | **G4: fails** [DEV]; memory-capacity curve of $z$ |
| M3 | **Unity: one system relating all its contents** | Aristotle (common sense), Descartes (indivisibility), Kant (unity of apperception), James (the stream is continuous) | integration (IIT), global availability (GWT) | I1, I3, G1 |
| M4 | **The mind's primary object is its own state** | Spinoza (idea of the body), Locke (reflection), Descartes (self-access) | interoceptive inference, higher-order monitoring | S1–S2, H1–H2 |
| M5 | **No central self; the "I" is attributed after the fact** | Hume (bundle), Nietzsche (§§ 16–19), Russell (no subject); extended: Mach, James's *Radical Empiricism* | illusionism, self-model theory, no-homunculus architectures | theory §6 (no controller), H4, composition level I3, H1 timing |
| M6 | **Perception is selection or inference, not a copy** | Plato (shadows), Kant (forms impose structure), Bergson (selection by possible action), Leibniz (minute perceptions below notice) | predictive processing, attention as precision, enactivism | P3, P4, K3 |

Two arguments are not mechanisms. They mark the limit of mechanism: Leibniz's mill and Descartes's conceivability argument (§4).

## 2. Convergence on Nagare's Stage 02

Three independent authors, writing 1781–1896, describe the capability RDM-01 currently lacks:

- **Kant**: synthesis needs *reproduction*, holding earlier parts of the manifold while later parts arrive, or there is no whole representation (`maps/08` premise 8).
- **James**: the experienced present is a saddle-back with breadth, a window in which succession is held together (`maps/10` premises 10–11).
- **Bergson**: memory becomes effective only by entering present activity; storing it is not enough (`maps/11` premise 8).

RDM-01 [DEV] has the storage half: content written into $S$ survives distractors before the query (0.991) and doubled delay (1.000). It lacks the active half: retrieved content in $z$ is lost to distractors after the query (0.50). In the canon's terms, Nagare has **Locke's and Hume's memory** but not **Kant's reproduction or James's specious present**.

This does not tell us *how* to fix it. It does sharpen what a fix must show: a retrieved item that stays **active and usable** (not just re-storable) through new input, with a measurable window (OIF G4 plus a memory-capacity curve on $z$).

## 3. Testable premises, ranked by cost and payoff

Each row is an `[E]` premise from a map, with the cheapest Nagare experiment that bears on it. "Bears on" means it tests the mechanical reading, never the experiential one.

| Rank | Premise (map) | Experiment | Cost | Why it matters |
|---|---|---|---|---|
| 1 | Specious present: the active window has breadth (10) | memory-capacity curve $MC(k)$ from a linear readout of $z_t$ on existing checkpoints | probe only | puts a number on the Stage 02 gap: stored window vs active window |
| 2 | Reproduction: holding while new input arrives (08) | Stage 02 remedies (a)–(c) on the before/after-query pair, with OIF §10 signatures | in plan | the current focus |
| 3 | Two memories differ in kind (11) | double dissociation: `freeze_S` vs a $W$ lesion across one-shot vs trained tasks | eval only | tests Nagare's own two-timescale design |
| 4 | Lesions block expression, not storage (11) | lesion the read-out edges, then restore them; does recall return? | lesion hook | separates storage failure from retrieval failure, useful for Stage 02 diagnosis |
| 5 | Mnemic causation reduces to a present trace (12) | trace transplant: $S_A$ into episode B (theory level I2) | eval only | how much of the history lives in $S$ vs $z$, $m$ |
| 6 | Custom: expectation tracks conjunction frequency (07) | A→B repeated $k$ times, then A→C; measure $\varepsilon$ and the answer | new task | direct test of the delta rule as Humean custom; OIF P2 |
| 7 | Indivisibility (03) | OIF I1 cut test; ring vs small-world | eval + new graph | the ring is probably very divisible (20 of 256 edges cut it in half) |
| 8 | Resemblance generalizes (07) | keys with graded similarity; transfer to never-paired similar keys | new task | Nagare's random embeddings currently make this untestable |
| 9 | Common sense binds modalities (02) | two-channel binding task | new task | cross-module availability (G1/G2) |
| 10 | Attribution is post hoc (09) | step-by-step confidence probe: does monitoring lead or lag the answer state? | probe only | first H1 data; Stage 07 groundwork |
| 11 | Minute perceptions sum to threshold (06) | repeated sub-threshold presentation; abrupt vs gradual onset | eval only | separates ignition (K3) from gradual accumulation |
| 12 | Fringe (10) | decode non-retrieved associates from $z$ at retrieval | probe only | is there graded co-activation, or a clean single retrieval? |

Ranks 1, 3, 4, 5, 10 and 12 need only probes or evaluations on existing checkpoints.

## 4. What stays out of reach

| Claim | Map | Why no Nagare result touches it |
|---|---|---|
| Inspection finds no *experience* in a machine (mill, strong reading) | 06 | inspection finds representations (weak reading, which Nagare refutes for itself); the strong reading is the hard problem |
| Conceivability implies possibility (real distinction) | 03 | conceptual |
| Certainty of the cogito | 03 | functional self-monitoring is not infallible self-knowledge |
| Forms, the Good | 01 | metaphysics |
| Substance monism, parallelism as fact | 04 | any model can be described two ways |
| Synthetic a priori knowledge, things-in-themselves | 08 | transcendental, not empirical |
| Neutral monism's truth | 12 | a framework choice |
| Problem of induction | 07 | justification, not mechanism |

The useful outcome of the canon for Nagare is not an answer to these. It is a vocabulary of **mechanical premises** that the canon took seriously for centuries, each now testable in a medium where every write is explicit.

## 5. Extended tier: where each work would slot in

Raw texts are in `raw/extended/`; no maps yet.

| Work | Joins mechanism | Specific value |
|---|---|---|
| Augustine, *Confessions* XI | M2 | time as "distension" of the mind: memory, attention, expectation held in one present |
| Hobbes, *Leviathan* I.1–3 | M1 | imagination as "decaying sense"; trains of thought, guided vs unguided |
| Hartley, *Observations on Man* | M1 | association plus neural vibrations: the first physiological learning rule |
| Descartes, *Discourse* IV–V | M4, limits | the cogito; the claim that machines cannot respond flexibly to every situation (a test of generalization) |
| Berkeley, *Principles* | M6 | idealism: *esse est percipi*, an extreme of "perception is all we have" |
| Schopenhauer, *World as Will and Idea* I | M5, M6 | representation; will as blind sub-personal drive (anticipates Nietzsche) |
| Huxley, *Method and Results* ("Animals are automata") | limits | epiphenomenalism: consciousness as a steam-whistle with no causal role (OIF H3 tests exactly "has a causal role") |
| Clifford, *Lectures and Essays* II | limits | mind-stuff: early panpsychism, the ancestor of IIT's consequences |
| Wundt, *Outlines of Psychology* | M2, M3 | apperception and the measured span of consciousness |
| Bergson, *Time and Free Will* | M2 | *durée* vs spatialized time |
| James, *Essays in Radical Empiricism* | M5 | "Does 'Consciousness' Exist?": consciousness as a function, not an entity |
| Sherrington, *Integrative Action* | M3 | the physiology of integration: synapse, convergence, the final common path |
| Mach, *Analysis of Sensations* | M5 | elements and the "unsavable ego": neutral monism before Russell |

Highest value for the next maps: **Huxley** (directly about whether monitoring has causal power: OIF H3), **Sherrington** (integration), **Augustine** (holding in time).
