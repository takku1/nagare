# 12 Russell — *The Analysis of Mind* (1921), Lectures I–IX

Source: `raw/core/12-russell-analysis-of-mind.txt`. Neutral stuff at lines 129 and 647–650; mnemic phenomena defined at 2137; mnemic causation at 2338; consciousness as a complex, non-universal property at 8593.

## Thesis

Neither mind nor matter is fundamental. Both are logical constructions from **neutral** events (sensations, images), grouped in two ways. What makes something mental is chiefly **mnemic causation**: a response that depends on the organism's past, not only its present stimulus. Consciousness is a complex and far from universal feature of mental life.

## Argument (reconstructed)

**Neutral monism (Lect. I)**
1. `[C]` Physics is making matter less material (events, not substances), and psychology is making mind less mental (behaviourism, the unconscious).
2. `[C]` Both can be built from one "neutral-stuff". A sensation is a member of a physical group (a thing's appearances) and of a mental group (a biography).

**Against the act–object view (Lect. I)**
3. `[C]` The supposed mental act or subject in "I see the table" cannot be found empirically (following James's "Does 'Consciousness' Exist?").
4. `[C]` So mental events need no subject. "I think" should be like "it rains".

**Mnemic causation (Lect. IV)**
5. `[D]` "Mnemic phenomena" are responses that "can only be brought under causal laws by including past occurrences in the history of the organism as part of the causes of the present response".
6. `[E]` Habit, memory, association and the influence of experience are all mnemic.
7. `[C]` Mnemic causation may be ultimate (action at a temporal distance), or it may reduce to present physical traces left in the brain. Russell leaves this open, while noting that the trace hypothesis is the natural physical one.

**Consciousness (Lect. IX, XV)**
8. `[E]` Most mental life (desire, belief, habit) can run without consciousness.
9. `[C]` Consciousness is a complex property: roughly, a belief accompanied by an image that refers to an object. It is "far from universal" among mental phenomena.

## Mechanism

- **Neutral monism**: one set of state variables, described two ways (as dynamics of a physical system, or as the system's own history of experience). Like Spinoza's dual aspect, but built bottom-up from events.
- **Mnemic causation is history dependence**: the response is $y_t = f(u_t, h_t)$ with $h_t$ a function of past inputs. The open question in premise 7 is whether $h_t$ is a **present physical state** (a trace) or irreducible dependence on the past.
- **Consciousness as non-universal**: most processing runs without the special complex. This is the empirical core of GNWT and of every "most processing is unconscious" claim.

## Modern descendants

State-space models and recurrent networks (the past matters only through a present state); neutral monism's revival (Chalmers's Russellian monism, `../consciousness/00-foundations/02`); the unconscious-processing literature; illusionism.

## Bearing on Nagare / OIF

Nagare answers Russell's open question (premise 7) by construction, and the answer can be checked causally.

| Premise | Test | Prediction | Status |
|---|---|---|---|
| 7: mnemic causation reduces to present traces | **trace transplant.** Run episode A to get $S_A$; run episode B to get $S_B$. Then present B's query with $S_A$ written in. If mnemic causation is fully mediated by the trace, the answer follows A's history. This is level I2 (transfer) of theory §4.1 | the behaviour follows the transplanted trace [DERIVED for the deterministic model: all history enters through $(z, S, m)$]; the empirical part is whether $S$ *alone* suffices or $z$ and $m$ also carry history | untested; a direct test of how much of the history lives in $S$ |
| 5–6: memory, habit and association are one family | Nagare's reduction claim (theory §8.3, H2): memory, holding and clean-up share one write | ablation profile: one lesion should knock out all mnemic capabilities together | untested |
| 8–9: consciousness is a non-universal complex | **OIF profile**: indicators are independent, and most processing should pass without the higher-order ones (H, S) | binding and recall work with no H or S indicator present | consistent so far: binding works [DEV], H and S untested |

## Out of reach

Whether neutral monism is true; whether there is a further fact about experience beyond the construction (the strong reading of premise 9).

## Anchors

- "\"stuff\" of the world is neither mental nor material, but a \"neutral …" (`raw/core/12-russell-analysis-of-mind.txt:129`)
- "… for which perhaps the least dangerous name is neutral-stuff." (`:650`)
- "\"mnemic phenomena\" to those responses of an organism which, so far as hitherto observed facts are concerned, can only be brought under causal laws by including past occurrences in the history of the organism as part of the causes of the present response." (`:2137-2140`)
- "provisionally what we may call \"mnemic causation.\"" (`:2338`)
- "IV. Consciousness is a complex and far from universal characteristic of mental phenomena." (`:8593-8594`)
