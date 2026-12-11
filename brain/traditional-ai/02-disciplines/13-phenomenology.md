# Phenomenology → traditional AI

Source: `../../phenomenology/` (Husserl, James, Augustine; time-consciousness). Spec: RPB (retention–protention buffer).

## Translation table

| Concept | Traditional AI equivalent | Status |
|---|---|---|
| primal impression | the current token's embedding | exists |
| retention (the just-past, held as just-past) | sliding-window attention; recency bias (ALiBi, FoX decay); the last few tokens' high attention | exists |
| retention of retentions (nested, fading) | multi-timescale states: S4/HiPPO, geometric decay spectra (S4D, LRU) | exists |
| protention (anticipation of the next) | next-token prediction; multi-token prediction heads; speculative drafts | exists |
| fulfilment / disappointment | prediction error = loss per token = surprisal | exists |
| retention ≠ recollection | in-window recency vs retrieval from KV / RAG | conceptual |
| specious present (James: a saddle-back of a few seconds) | effective attention window where recency dominates | measurable |
| postdiction (cutaneous rabbit, colour phi) | bidirectional context; delayed commit; revision in diffusion LMs | exists outside causal LMs |
| commit after revision | wait-k simultaneous translation (Ma et al. 2019); streaming ASR right-context | **exists** |
| longitudinal intentionality (time awareness of the flow itself) | explicit time-since features; positional awareness | weak |
| Laplace / time-cell memory (log-compressed timeline) | multi-rate leaky integrators with an inverse transform | niche |

## What mainstream AI already shows

- **Retention and protention are the transformer's native mode.** Causal attention keeps the past; the training objective is protention. In that sense LLMs have the time structure phenomenology describes, without any slots.
- **Revision windows exist** in simultaneous translation and streaming speech, where committing too early is costly and waiting too long adds latency.
- **Log time** shows up in SSM initialisations that spread decay rates geometrically.

## Where it falls short

1. **No commit stage.** Causal LMs emit and commit each token at once (l = 0). Nothing is offered to a held store "at the edge of the window" after the content has been disambiguated.
2. **Retention is not separated from storage.** In a transformer the just-past and the long-past are both KV entries; they differ only in learned recency bias.
3. **NB1's explanation.** RDM-01 died at D = 0 under amnesia because it had no retention. A transformer with its KV cache frozen at encoding would show the same: without a separate retention buffer, every just-past item is in storage.

## Built conventionally: RPB in a transformer

```
retention:   sliding window of the last w token states (variant A), or
             F_k(t) = e^{−s_k} F_k(t−1) + ι_t  for k = 1..K rates (variant B, Laplace)
protention:  π_t = W_π · [R_t, slots, read(S)]   → multi-token prediction heads (next k)
revision:    for j ≤ l, the latent at depth j is updated by later tokens (bidirectional within window)
commit:      the token state leaving the window at depth l is offered to slot entry with score ρ
```

- Variant A is a local attention layer with window w and no causal-only restriction inside the last l positions.
- Variant B is a diagonal SSM with fixed, geometrically spaced real eigenvalues. Decoding age from it gives a log-scaled (Weber-like) resolution.

## Benchmarks in ML form

| Test | ML version |
|---|---|
| T1 time-since | linear probe recovers marker age j ≤ w (R² > 0.9); variant B: constant relative error |
| T2 order | pairwise order within w ≥ 95% |
| T3 revision | ambiguous token relabelled by disambiguation within l steps, not after |
| T4 independence | T1–T3 with storage frozen (KV writes blocked beyond the window) |
| PHB5 | NB1 + RPB: recall at D ≤ w survives storage lesion |
