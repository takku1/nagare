# Primer 3: transformers and attention

The transformer (Vaswani et al. 2017) [K] is the default architecture of modern AI. Every LLM is one.

## The block

Each position holds a vector in the **residual stream**. A block applies two sublayers, each added back to the stream:

```
x ← x + Attention(Norm(x))     mixes information across positions
x ← x + MLP(Norm(x))           transforms each position on its own
```

A decoder-only LLM stacks 30–120 of these and predicts the next token with a causal mask: position t can see positions ≤ t.

## Attention

For each position: a query q, key k and value v, all linear maps of x.

```
o_t = Σ_{s≤t} softmax_s(q_t · k_s / √d) v_s
```

- Multi-head attention runs several of these in parallel with separate projections.
- **Attention is a modern Hopfield retrieval step** (Ramsauer et al. 2021) [K]: q is the probe, keys are stored patterns, softmax is the energy-based cleanup. Compare the cleanup attractor of `../../cognitive-science/ai/spec.md`.
- The MLP sublayers act as key–value memories (Geva et al. 2021) [K]. Much factual knowledge lives there.

## The KV cache: what a transformer "carries"

During generation, every past position's k and v are kept in the **KV cache**. Its size grows linearly with context length. The model never forgets within the window, and it never has to decide what to keep.

In brain/ terms (developed in `../01-core/01-bounded-present-in-ml.md`):
- the cache is a perfect, uncompressed, **cue-addressed** buffer: content is reached by a query that matches its key;
- the residual stream at the current position is the only state that every later computation at t reads without a key.

This is why "LLMs pass working-memory tasks" is ambiguous. A 2025 study argues standard n-back tests let models *look up* items in context instead of holding them (arXiv 2505.10571) [V]. That is storage passing a presence test, the same confound `brain/` names in RDM-01 (`../../UNDERLYING-ANALYSIS.md` §2).

## Position and time

- **Absolute / sinusoidal** positions (original), **RoPE** (rotary; Su et al. 2021) [K]: rotates q and k by a position-dependent angle. A rotation by a fixed step is the shift update of the ring attractor (`../../comparative-cognition/ai/spec.md`, CHS).
- **ALiBi** (Press et al. 2022) [K]: a linear penalty on attention logits with distance, a built-in fade.
- **Forgetting Transformer (FoX)** (Lin et al., ICLR 2025) [V]: a data-dependent scalar forget gate per step, applied as a cumulative log-decay on the logits. It needs no positional embedding. This is a gated retention window in softmax attention.
- **Sliding-window attention** (Longformer, Mistral) [K]: attend only to the last w positions, a hard retention window.

## Known phenomena worth mapping

| Phenomenon | Reference | brain/ link |
|---|---|---|
| **induction heads**: copy the token that followed the last occurrence of the current token | Olsson et al. 2022 [K] | form in a sudden phase change during training: developmental stage transition (`../../developmental/`) |
| **attention sinks**: early tokens absorb excess attention; keeping them stabilises streaming | Xiao et al. 2023 (StreamingLLM) [K] | a resting "occupied" state; a crude monitor default |
| **lost in the middle**: mid-context facts are used worse than early or late ones | Liu et al. 2023 [K] | primacy and recency (`../../cognitive-psychology/`): serial position curves |
| **attention entropy grows with n-back load** | NeurIPS 2024 [V] | dispersion as the capacity limit (§3.2) |
| **context rot**: quality falls with long, distractor-filled context | RULER (Hsieh et al. 2024), BABILong (Kuratov et al. 2024) [K] | interference without a gate |

## Variants

- **Mixture of experts (MoE)** (Shazeer et al. 2017; Fedus et al. 2021) [K]: a learned router sends each token to a few expert MLPs. Routing is a gate over modules (thalamic gating; GWT modules).
- **Perceiver** (Jaegle et al. 2021) [K]: a small set of latent vectors cross-attends to a large input. A **limited-capacity workspace** with broadcast (`../02-disciplines/16-consciousness.md`).
- **Universal / looped transformers, ACT** (Dehghani et al. 2019; Graves 2016) [K]: reuse layers for a variable number of steps. Adaptive computation is evidence accumulation to a bound (`../../psychophysics/`).
- **Memory tokens / Recurrent Memory Transformer** (Bulatov et al. 2022) [K]: a few extra tokens carried from one segment to the next. **These are the closest existing analogue of K held slots.**

## The one-line summary

A transformer has enormous storage (weights + KV cache) and a thin presence (one residual vector per position, per layer). It solves holding by never forgetting inside the window. Every brain/ question about *what to keep* only arises once the window is bounded, which is where `04-memory-beyond-context.md` begins.
