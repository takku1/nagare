# Gestalt → traditional AI

Source: `../../gestalt/` (perceptual organisation, formal models, thinking, development). Spec: OBE (organisation before entry) + U measure.

## Translation table

| Concept | Traditional AI equivalent | Status |
|---|---|---|
| grouping by proximity, similarity, common fate | spectral clustering; slot attention (Locatello et al. 2020); object-centric learning (MONet, SAVi) | exists |
| Prägnanz = minimum description length | BPE tokenization; VQ-VAE codebooks; MDL model selection | exists |
| figure–ground | segmentation (Mask R-CNN, SAM) | exists, supervised |
| units of capacity are groups | object slots; tokens as chunks | exists in vision, untested as a capacity law in LLMs |
| multistability (Necker cube) | mode switching in energy-based models; sampling between modes | rare |
| insight / restructuring | phase changes in training (grokking); in-context "aha" in reasoning traces | anecdotal |
| Einstellung (set blocks better solution) | reasoning models locking onto a first approach; prompt anchoring | observed |
| transposition (relations, not absolutes) | relational / analogical reasoning benchmarks; equivariant networks | partial |
| second-order isomorphism | representational similarity analysis (RSA) | shared method |

## What mainstream AI already does

- **Slot attention** is the Gestalt grouping stage as a differentiable module: K slots compete for input features by iterated softmax over slots, so each slot ends up owning a group. It is the OBE spec's "slot-attention-style competitive assignment".
- **Tokenisation** is organisation before entry for text: the model never sees characters, it sees learned chunks.
- **Vision transformers** learn grouping implicitly; DINO features cluster into objects without labels (Caron et al. 2021) [K].

## Where it falls short

1. Organisation happens at the input (tokens, patches) and is fixed. It is not re-done for the content that is about to be held.
2. No measure of organisation quality like U (cut stability × law fit).
3. Release by **adaptation** (a held interpretation gives way on its own over time) has no ML equivalent; held states are released only by new input or the window ending.
4. Progress monitoring as a release trigger (stuck → restructure) exists only in agent scaffolds ("try another approach") as prompted behaviour.

## Built conventionally

```
tokens → affinity (learned: proximity, feature similarity, common update sign)
       → slot attention, m groups
       → each group summarised to one vector (bundle)
       → groups, not tokens, compete for the K held slots
```

- **Training signal:** the downstream holding loss. Groups that make the K-slot bottleneck lossless get reinforced, which is MDL in practice.
- **Adaptation release:** each slot carries an "age-weighted fatigue" term that lowers its retention score over time unless refreshed by use. Gives gamma-like dwell times (GB6).
- **Progress monitor:** track the change in task loss (or a learned value) per reasoning step; a plateau raises the release probability of current slots. A learned version of "Einstellung breaking".

## Benchmarks in ML form

| Test | ML version |
|---|---|
| O1 distance law | P(two tokens assigned to one slot) vs token distance |
| O2 cue additivity | logistic fit over proximity and similarity cues; interaction ≈ 0 |
| O3 capacity in groups (GB4) | recall from K slots with grouped vs ungrouped inputs; capacity counts groups |
| U measure | ARI of slot assignment under small input noise × fit to law predictors |

O3 is the one worth running on a real LLM with a capped cache: does recall scale with meaningful chunks or raw tokens?
