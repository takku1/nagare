# The bounded present in ML terms

Recasts `../../UNDERLYING-ANALYSIS.md` §0–§2 for an ML reader.

## 1. The problem is a standard one

The bounded-present problem is **learning a recurrent state under a memory budget**:

```
M_t = F(M_{t−1}, x_t, a_{t−1})        maximise  E[Σ γ^t r_t] − β·C(M)
```

ML knows this as:
- a **POMDP with a learned belief state** (RL with recurrent policies, Dreamer's latent state);
- the **predictive information bottleneck**, min I(M; past) − β I(M; future) (Tishby et al.; used in VIB, Alemi et al. 2017) [K];
- **streaming / online sequence modelling with bounded state**, which is what SSMs, RNNs and KV-budgeted transformers do.

A full-context transformer *sidesteps* the problem: with C(M) = 0 up to the window, it keeps everything. That is why brain/ questions look strange from inside LLM practice. They only bite once the cache is budgeted, the episode outgrows the window, or the model is recurrent.

## 2. Where storage and presence live in a transformer

`brain/` splits carried state into storage S (needs a key at use) and presence H (an argument of F at every step, no key). In a decoder LLM:

| Component | Storage or presence? | Why |
|---|---|---|
| pretrained weights | **storage (slow)** | reached only by activations that address them; a fact in an MLP is silent until a query activates it |
| KV cache | **storage (fast, perfect, in-window)** | every past position is reachable *only* through q·k matching. Softmax attention means unmatched content contributes little |
| residual stream at position t | **presence** | every layer at t reads it with no key |
| sink tokens / BOS | presence-like default | attended at every step regardless of content (Xiao et al. 2023) [K] |
| chain-of-thought tokens just emitted | **retention**, then storage | the last few tokens get high attention by recency; older ones need matching |
| RNN/SSM state h_t, DeltaNet S_t | mixed | h_t enters F every step (presence) but superposes many items, and most are read back by a query (storage) |
| memory tokens (RMT), Perceiver latents | **presence (slots)** | a small set every position attends to by design |

**The KV cache is the important case.** Under brain/'s defining test, *content c is present at t iff F at t depends on c with the query channel clamped*. Clamp the query (fix q at a neutral value) and the attention output becomes roughly a uniform average over the cache: individual items are diluted by 1/n. So in-context items are **stored**, not held, even though they are never forgotten. A transformer passes working-memory tests by perfect lookup, which is the confound named for n-back by arXiv 2505.10571 [V] and for RDM-01 in `../../UNDERLYING-ANALYSIS.md` §2.

**Third case (from Nagare Sprint 3).** Activated storage: a stored association that has been sparsely up-weighted so it wins retrieval without an explicit key. In a transformer the analogue is a KV entry with a large learned logit bias, such as an attention sink or a pinned system-prompt instruction that every head attends to. It passes the presence test while living in storage. TRIM-KV-style retention scores [V] could be read as learning which entries deserve this bias.

## 3. The causal presence test, for transformers

Operationally (`../04-evaluation/02-lesions-and-readouts.md` has the protocol):

1. **Key-clamp test.** At step t, replace every query that could address c with a matched control query. If the output still depends on c (measured by swapping c for c′ and comparing logits), c is present.
2. **Cache-lesion vs state-wipe pair** (NB1 in ML form):
   - *storage lesion*: delete c's KV entries after encoding (or zero the DeltaNet write for c);
   - *presence wipe*: zero the residual / recurrent state carried across a segment boundary, or the memory tokens.
   - The double dissociation tells you which carrier the model used.
3. **Amnesic probing** (Elazar et al. 2021) [K]: project out c's direction from the residual stream; if behaviour holds, the probe was finding a decodable but unused trace (H1 revised in `../../SYNTHESIS.md`).

No standard ML benchmark does this. Long-context benchmarks score *recall*, which cannot tell the two carriers apart (`../../UNDERLYING-ANALYSIS.md` §6, item 1).

## 4. When presence is worth having in a traditional model

Presence costs state. It pays only when re-acquisition is expensive:

| Re-acquisition route | ML form | When it fails, so presence is needed |
|---|---|---|
| retrieve from storage | attention over KV cache; RAG | the cache is evicted / window exceeded; no cue at use time (the query does not name the item, as in retro-cue G4 after the cue) |
| re-sample the world | tool call, re-read a document, look again | the world has changed or the call is costly (`../../embodied/`, EM4) |
| recompute | rerun the reasoning | long chains; compounding error p^k |

So the conventional design question is not "add working memory" but **"given a cache budget and a cost for re-reading, which few items should be kept in a keyless form?"** That is the VoH rule (`02-five-cores-in-ml.md` §3).

## 5. What this buys an LLM engineer

- A diagnostic: is a long-context failure a *storage* failure (evicted, overwritten) or a *presence* failure (stored but not brought to bear unasked: the model "knew" but did not use it)? The second is the goal-neglect / "strong memory, weak control" pattern [V].
- A design rule: give the model a small set of keyless slots, a learned entry score, an explicit eviction head and a currency tag, instead of relying on attention to rediscover what matters at every step.
- A test protocol borrowed from neuropsychology that the interpretability community mostly lacks: matched random-lesion null controls (`../../neuropsychology/ai/spec.md`, S3).
