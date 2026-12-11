# Neuroscience → traditional AI

Source: `../../01-neuroscience/` (22 files: parts, systems, whole brain).

## The component map

A conventional AI stack already has a rough counterpart for each major brain system. The match is functional, not anatomical. [LIT for the brain side; analogies are interpretive]

| Brain system | What it does (brain/) | Traditional AI counterpart | Fit |
|---|---|---|---|
| neurons, synapses (01, 03) | spiking units; plastic weights with short- and long-term dynamics | rate units; static weights after training; fast weights in linear attention | weak at the unit level; fast weights ≈ short-term plasticity |
| neuromodulators (04, 11) | a few nuclei broadcast gain, plasticity and state | global hyperparameters (learning rate, temperature, discount) fixed by hand; hypernetworks and NM-RNNs as learned versions | **missing as state-dependent control** in standard models |
| cortex (06) | layered, hierarchical, recurrent local circuits | stacked transformer blocks; CNN hierarchies for vision | good for hierarchy; transformers lack within-pass recurrence |
| thalamus (07) | relay and gating of what reaches cortex | attention routing; MoE router; gating of inputs | partial |
| basal ganglia (08) | action selection; dopamine RL; gating of PFC working memory | RL policy heads; TD learning; gated entry (PBWM) | good for RL; **gated WM entry absent from LLMs** |
| hippocampus (09) | fast episodic binding; replay; consolidation | RAG / kNN memory; experience replay buffers; Tolman–Eichenbaum Machine | good for retrieval; consolidation (offline distillation into weights) rarely done online |
| cerebellum (10) | supervised forward models; timing | supervised predictors; world-model dynamics heads | good |
| amygdala, reward, insula (12) | value, salience, interoception | reward models; value heads | partial; interoception (self-state modelling) missing |
| sensory systems (13) | hierarchical feature extraction, normalization, adaptation | CNNs, ViTs, audio encoders; LayerNorm | good |
| motor systems (14) | hierarchical control, CPGs, optimal feedback control | robot policies, diffusion policies, model-predictive control | good in robotics |
| PFC, attention, executive (15) | working memory, cognitive control, task sets | the residual stream + attention + prompts/system instructions | **weakest match: control lives in the prompt, not in a mechanism** |
| language network (16) | dedicated, left-lateralised, dissociable from reasoning | LLMs (language + much else in one model) | LLMs fuse what the brain separates |
| plasticity (17) | local, three-factor, homeostatic | backprop + Adam; no homeostasis | different by design |
| rhythms and sleep (18) | oscillations coordinate timing; sleep consolidates and renormalises | none in standard models; replay and distillation offline | missing |
| development (19) | growth, pruning, critical periods | curriculum, pruning, progressive growth | partial |
| energy (20) | 20 W; sparse firing | MoE sparsity; quantisation; early exit | ML is ~10⁴–10⁶× less efficient per operation [CONJ order of magnitude] |
| large-scale networks (21) | hubs, rich club, default mode | residual stream as shared bus; MoE experts | partial |

## The five recurring ideas, in ML terms

From `../../01-neuroscience/README.md`:

1. **Recurrence everywhere** → transformers are feedforward within a pass; recurrence comes only through generated tokens. SSM/linear-attention hybrids restore it. For holding, recurrence is required (Core 1).
2. **Few broadcast signals tune many circuits** → ML has no learned global modulators in mainstream LLMs. The nearest are MoE routers and per-layer learned temperatures. A conventional design would add a small modulator network outputting (write gain, hold gain, release, temperature) per step (`10-affective.md`).
3. **Learning comes in kinds** (Doya 1999) → ML has all four: self-supervised (cortex), RL (BG), supervised (cerebellum), retrieval/episodic (hippocampus). It rarely combines them in one agent.
4. **Stability is actively maintained** → ML stabilises with normalisation and clipping during training, then freezes. Continual-learning work (EWC, replay) is the nearest to homeostasis.
5. **Energy is a hard constraint** → ML's version is the KV-cache and FLOP budget, which is exactly what forces the bounded present (`../01-core/01-bounded-present-in-ml.md` §1).

## How a "traditional AI brain" would be assembled

A conventional engineer building from this map would write:

```
encoders (sensory)  →  transformer trunk (cortex)  ⇄  retrieval memory (hippocampus)
                              ↑   ↓
              router / gate (thalamus + BG)  ←  value head + TD (BG/DA)
                              ↓
            small slot workspace (PFC)  →  policy / LM head (motor / language)
modulator net (brainstem) → sets write gain, gate gain, temperature for every module
offline phase (sleep) → replay + distil fast memory into weights
```

That is essentially the Held Present Transformer of `../03-architecture/01-held-present-transformer.md` plus an offline consolidation phase.

## Gaps worth noting

- **Modulators as state.** The clearest thing neuroscience offers that LLMs lack.
- **Offline consolidation.** Fast memory → weights without catastrophic forgetting.
- **Recurrence within inference.** Needed for holding without an ever-growing cache.
