# Psycholinguistics → traditional AI

Source: `../../psycholinguistics/` (foundations, sentence processing). Spec: SG-G4 synthetic-grammar holding suite.

This is the discipline closest to mainstream AI, because LLMs are now standard psycholinguistic models.

## Translation table

| Concept | Traditional AI equivalent | Status |
|---|---|---|
| surprisal theory (Hale 2001; Levy 2008) | LM negative log probability per token | **identical**; LM surprisal predicts reading times |
| dependency locality (Gibson) | attention distance; long-range agreement | measured in LMs |
| agreement attraction | Linzen, Dupoux & Goldberg (2016) and later work: LMs make human-like attraction errors | **observed** [K] |
| center-embedding limit (~2–3) | LMs degrade on deep nesting; Dyck-language studies | observed |
| cue-based retrieval with similarity interference (Lewis & Vasishth) | attention retrieval under similar keys | arguably the same mechanism |
| garden-path reanalysis | LMs underpredict the size of garden-path effects (van Schijndel & Linzen 2021) | **observed gap** [K] |
| eye–voice span (~5 words) | lookahead; wait-k | exists outside LLMs |
| McElree's focus of ~1 item | none in LMs | missing |
| Saussure: in praesentia vs in absentia | current residual vs KV cache | conceptual |
| inner speech as control | chain-of-thought | exists |
| larger LMs fit reading times worse | Oh & Schuler (2023): bigger models predict rare words too well | **observed** [K] |

## What mainstream AI already shows

- LM surprisal is the best single predictor of reading time, until models get very large and become superhumanly good at predicting rare words (Oh & Schuler 2023) [K]. A human-like model must be *worse* in a specific way: bounded memory.
- Surprisal alone underpredicts garden-path difficulty (van Schijndel & Linzen 2021) [K]. Something beyond prediction, reanalysis cost, is needed. brain/ says it is the **release cost** of a hard latch.
- Agreement attraction in LMs matches humans in kind.

## Where it falls short

1. **Unbounded memory hides the locality cost.** A full-context transformer pays no extra for distance, so dependency-locality effects are weak or absent unless memory is bounded.
2. **No reanalysis.** Autoregressive LMs never revise committed tokens, so they have no garden-path *cost*, only a surprisal spike.
3. Surprisal is an *update* signal. Psycholinguistics confirms P2: what must be held (an open dependency) is not what is surprising.

## Built conventionally

- **Bounded-memory LM as a psycholinguistic model:** an HPT with K ≈ 2–4 slots and a short retention window. Prediction: locality costs and center-embedding limits appear at depth ≈ K, and garden-path costs equal surprisal plus a release term.
- **Open-dependency slots:** when a head is read that predicts a later dependent (a subject awaiting its verb), ρ should be high until the dependency closes, then the slot is released. Training signal: distilled future attention from verb to subject.
- **Revision window:** let the model re-label the last l tokens' latent parse before latching into slots (`13-phenomenology.md`).

## Benchmarks in ML form (SG-G4)

| Task | ML version | Prediction for a bounded HPT |
|---|---|---|
| `agree(d, r)` | head, d fillers with r competing heads, closer | accuracy falls with r (interference), not with d once held |
| `nest(n)` | n nested openers, closers | cliff at n ≈ K |
| `interfere(s)` | target and distractors share s features | attraction errors rise with s |
| `surp_loc(p, d)` | predictability × distance | additive costs: surprisal and locality separable |
| `garden(t)` | ambiguous prefix | cost = surprisal + reanalysis (release) |

Plus naturalistic: reading-time fit (surprisal from an HPT vs a full-context LM) on standard eye-tracking corpora.
