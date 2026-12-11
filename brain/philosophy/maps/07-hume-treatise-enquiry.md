# 07 Hume — *Treatise*, Book I (Pt I; Pt III; Pt IV § 6) and *Enquiry* §§ 2–7

Sources: `raw/core/07a-hume-treatise.txt`, `raw/core/07b-hume-enquiry.txt`. Association laws at Treatise line 731; the bundle self at 8985–9010; custom at Enquiry 1360.

## Thesis

All ideas are fainter copies of impressions, combined by three laws of association. Causal belief is a habit formed by constant conjunction, not an insight into necessity. The self is no more than a bundle of perceptions in flux; introspection never finds a perceiver apart from them.

## Argument (reconstructed)

**Copy principle and association**
1. `[E]` Every simple idea is a copy of a prior simple impression (Treatise I.I.1; Enquiry § 2).
2. `[E]` Ideas are joined by three principles: resemblance, contiguity in time or place, and cause and effect (Treatise I.I.4).

**Causation (Treatise I.III; Enquiry §§ 4–7)**
3. `[C]` No a priori reasoning reveals an effect from a cause; any effect is conceivable without its cause.
4. `[E]` After observing a constant conjunction of A and B, the mind, on seeing A, comes to expect B. This transition is produced by **custom**, not reason.
5. `[C]` The idea of necessary connection is the felt determination of the mind to pass from A to B, projected onto the objects.
6. Conclusion: "Custom, then, is the great guide of human life."

**Personal identity (Treatise I.IV.6)**
7. `[E]` When I look inward, "I never can catch myself at any time without a perception, and never can observe any thing but the perception".
8. `[C]` So the self is "nothing but a bundle or collection of different perceptions", a theatre with no stage separate from the scenes.
9. `[E]` The belief in a unified, persisting self comes from the smooth, resembling, causally linked succession of perceptions, which the imagination runs together.

(Hume himself, in the Appendix, confessed he could not make the bundle view fully coherent.)

## Mechanism

Hume is the most directly machine-translatable author in the canon.

| Hume | Learning-rule counterpart |
|---|---|
| contiguity in time | Hebbian co-activity; STDP's temporal window |
| resemblance | similarity-based generalization (shared features → shared associations) |
| cause and effect, by constant conjunction | **predictive** association: a rule that learns $p(B \mid A)$ and stops changing once $B$ is expected, which is the delta rule |
| custom as expectation | a learned prediction; its violation is surprise |
| necessary connection as the mind's felt transition | the prediction signal itself, read as a property of the world |
| bundle self | no central controller; global behaviour from local association |

## Modern descendants

Associationism → Hebb → connectionism; Rescorla–Wagner and the delta rule (learning stops when the outcome is predicted); predictive processing; Bayesian accounts of causal learning; the "no-self" positions (Metzinger, illusionism) (`../consciousness/00-foundations/02`).

## Bearing on Nagare / OIF

Nagare's write rule is close to Hume's laws in code.

| Premise | In Nagare | Test | Status |
|---|---|---|---|
| 2: contiguity | outer-product write $\varepsilon_t z_t^\top$ joins what is active together | binding | [DEV] pair-correct 1.000 at P = 8 |
| 4: constant conjunction → expectation, then learning stops | delta write: $\varepsilon = d - \hat d$ shrinks as the input becomes predicted, so writing stops [DERIVED] | **OIF P1** (suppression with repetition) and **P2** (mismatch response when the conjunction is broken) | untested |
| 2: resemblance | not tested: token embeddings are random, so there is no similarity structure to generalize over | **new**: give keys graded similarity; does a stored association transfer to a similar, never-paired key? | proposal |
| 7–9: bundle, no perceiver | no module, no controller (theory §6) | **theory H4** (emergent organization) and **OIF S** (does any self-model form?) | by design / untested |

A Hume-specific prediction: if causal expectation is just custom, the medium's "expectation" for B after A should **track conjunction frequency** within the episode, and break down when the conjunction is reversed. That is directly testable with a sequence task where A→B repeats $k$ times and then A→C appears.

## Out of reach

The problem of induction (justification of expectation) and whether causation is anything beyond regularity. Nagare can show how expectation forms, not whether it is justified.

## Anchors

- "… are three, viz. RESEMBLANCE, CONTIGUITY in time or place, and CAUSE and EFFECT." (`raw/core/07a-hume-treatise.txt:731`)
- "I never can catch myself at any time without a perception, and …" (`:8985`)
- "… they are nothing but a bundle or collection of different perceptions, which succeed each other with an inconceivable rapidity, and are in a perpetual flux and movement." (`:9001-9003`)
- "The mind is a kind of theatre, where several perceptions successively make their appearance" (`:9008`)
- "Custom, then, is the great guide of human life." (`raw/core/07b-hume-enquiry.txt:1360`)
- "after the constant conjunction of two objects--heat and flame" (`:1267`)
