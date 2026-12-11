# Consciousness science → traditional AI

Source: `../../consciousness/` (theories, measures, dynamics, empirical, synthesis; especially `05-synthesis/02-artificial-systems.md`).

**Non-claim, inherited from brain/.** Nothing here says whether any system has experience. The question is which *functional organisations* the theories point at, and how a conventional AI would implement them.

## Theories → conventional architecture features

| Theory | Functional claim | Conventional implementation | In current LLMs? |
|---|---|---|---|
| Global workspace (Baars; Dehaene) | limited-capacity workspace, ignition, broadcast to modules | Perceiver latent bottleneck; shared workspace among modules (Goyal et al. 2022); memory tokens read by all layers | broadcast partial (residual stream); **no capacity bottleneck** |
| Recurrent processing (Lamme) | recurrence within perception | RNN/SSM layers; looped transformers | no recurrence within a forward pass |
| Higher-order theories | metacognitive monitoring of first-order states | confidence heads; meta-d′; self-evaluation | partial and contested [V] |
| Attention schema (Graziano) | a model of one's own attention used for control | a head predicting where attention will go, feeding back into control | missing |
| Predictive processing | predictive coding hierarchies | next-token prediction; PredNet; ELBO training | prediction yes, hierarchical error units no |
| IIT | integrated causal structure (Φ) | not derivable as a functional property | excluded by the indicator method |
| Agency and embodiment (AE-1, AE-2) | goal-directed learning; output–input contingency models | RL agents; world models | in agents, not base LLMs |

## The indicator method

Butlin et al. (2023) [K] derive indicator properties from each theory and check AI systems. Conclusion then: no current system was a strong candidate, but no obvious technical barrier existed. The held present overlaps several indicators:

| Held Present property | Indicators it touches |
|---|---|
| H2 available (multi-consumer) | GWT-3 broadcast |
| capacity limit (K slots) | GWT-2 bottleneck |
| H3 protected + H4 selected | GWT-4 state-dependent attention |
| H5 monitor | HOT-2 metacognitive monitoring; AST-1 |
| recurrence of held state | RPT-1 |

So a conventional HPT would satisfy more indicators than a plain LLM *by construction*. That is a statement about architecture, not about experience.

## What a conventional "workspace" looks like

```
modules (specialist layers / experts)  →  write candidates
            ↓  competition (VoH scores, softmax over candidates)
K workspace slots (memory tokens)      →  broadcast: every module and layer cross-attends to slots
            ↓
monitor head: occupancy, currency, reliability of each slot → gates entry/release
```

Ignition can be operationalised as a bimodal distribution of slot-entry scores (all-or-none entry), testable as XB6 (`09-cognitive-science.md`).

## What brain/ adds beyond the indicator list

- **Causal criteria.** Indicators are often checked by inspecting architecture. brain/ insists on interventions: clamp-the-query presence tests, lesion pairs, monitor clamps (H5's "clamp intervention").
- **The integration problem (U)** is listed as open in `../../UNDERLYING-ANALYSIS.md` §8. In ML terms: does one resultant come out of many held items (a single answer that depends on all of them), or do slots act independently? Measurable by the dependence of output on pairs of slots (interaction terms in attribution).
