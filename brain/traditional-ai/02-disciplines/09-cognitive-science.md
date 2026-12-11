# Cognitive science → traditional AI

Source: `../../cognitive-science/` (architectures, binding and composition). Spec: VSA-slot (bind–hold–cleanup).

## Translation table

| Concept | Traditional AI equivalent | Status |
|---|---|---|
| ACT-R buffers vs declarative memory | context window / scratchpad vs RAG store; agent working memory vs long-term memory | exists in agent scaffolds |
| Soar, the Common Model of Cognition | LLM agent architectures (CoALA, Sumers et al. 2023) explicitly map onto it | **exists** [K] |
| global workspace | Perceiver latents; shared workspace (Goyal et al. 2022) | partial |
| Spaun | large spiking cognitive model | niche |
| vector-symbolic architectures (HRR, MAP, FHRR) | VSA in ML; hyperdimensional computing | niche |
| tensor product representations | TP-Transformer (Schlag et al. 2019); fast-weight outer products | exists |
| binding problem | attention binds by query–key match; superposition crosstalk | partly solved by attention |
| systematicity (Fodor & Pylyshyn) | compositional generalisation: SCAN, COGS, CFQ | **LLMs still fail many splits** |
| composition depth decays as p^k | "Faith and Fate" (Dziri et al. 2023): multi-step accuracy decays multiplicatively | **observed** [K] |
| cleanup memory | attention over a codebook = one Hopfield step | exists |
| the capacity law N ≈ d / 2ln(M/ε) | superposition interference; linear-attention capacity | exists |

## What mainstream AI already shows

- **Every working agent architecture splits buffers from storage.** CoALA describes LLM agents with working memory, episodic, semantic and procedural stores, which is the Common Model restated. So the storage ≠ presence split is engineering consensus in agents, even though it is absent *inside* the network.
- **Composition decays multiplicatively** with depth in LLMs, the p^k law of VSA-slot V4.
- **Attention solves much of the binding problem** by matching queries to keys, but under superposition it degrades as the capacity law predicts.

## Where it falls short

1. Inside the transformer there are no buffers: ACT-R's "one chunk per buffer, persisting until changed" has no counterpart except memory tokens.
2. Held items are not cleaned up. Residual vectors drift with each layer; nothing snaps them back to a codebook attractor, so errors compound in long chains (one reason for p^k decay).
3. Systematicity is achieved by scale and data, not guaranteed by mechanism. Held-out role–filler combinations still fail.

## Built conventionally: a VSA slot inside a transformer

```
codebook C ∈ ℝ^{M×d}                    learned (or fixed bipolar)
bind(a, b)   = a ⊙ b                    MAP binding; or circular convolution (HRR)
bundle(xs)   = norm(Σ xs)
cleanup(x)   = softmax(β·C x)ᵀ C        one attention step against the codebook (Hopfield)
slot entry:  h ← cleanup(x)             when gate open; else h ← h
query role r: f̂ = cleanup(h ⊙ r)
```

- The slot holds a bundle of role–filler pairs. Every chain step goes unbind → cleanup → unbind, so noise is removed at each hop, which should flatten the p^k decay compared with an uncleaned residual stream [CONJ, testable].
- Cleanup is just a cross-attention layer with codebook keys, so it trains with backprop and fits a standard block.

## Benchmarks in ML form

| Test | ML version |
|---|---|
| V1 capacity | query accuracy vs bundled pairs N; compare with d / 2ln(M/ε) |
| V2 systematicity | held-out role–filler combos equal seen ones (SCAN-style split on slot contents) |
| V4 chain | k-step dereference; log accuracy linear in k; compare cleanup vs no-cleanup |
| XB1 | the same on a learned TPR (DeltaNet S) vs VSA reference |
