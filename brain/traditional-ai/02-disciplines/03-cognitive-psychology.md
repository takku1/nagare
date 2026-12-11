# Cognitive psychology → traditional AI

Source: `../../cognitive-psychology/` (attention, working memory, long-term memory, representation, judgment, learning). Spec: CWM task suite.

## Translation table

| Concept | Traditional AI equivalent | Status |
|---|---|---|
| Atkinson–Shiffrin, primary vs secondary memory | residual stream / recurrent state vs KV cache + weights | exists, never named as such |
| Baddeley's multicomponent WM | separate buffers per modality; MoE experts | weak |
| Cowan's focus (~1) + activated LTM (~4) | one current residual vector + a handful of highly attended KV entries | arguable; measurable by attention mass |
| Oberauer's three tiers (focus, direct access, activated LTM) | memory token in use / pinned tokens / KV cache | partial |
| activity-silent WM (Wolff 2017; Rose 2016) | fast-weight storage that is not visible in activations (DeltaNet S) | **direct match**: held in synapses, revived by a ping (a query) |
| retro-cue benefit | a query that reweights cached items before the probe; SnapKV-style query-guided retention | exists in systems form |
| attentional blink | serial bottleneck in a recurrent controller | no clean LLM analogue |
| TVA / biased competition | softmax attention with learned bias terms | good |
| serial position (primacy, recency) | "lost in the middle" (Liu et al. 2023) | **observed in LLMs** |
| proactive interference and release | in-context interference from similar earlier examples | observed, rarely measured as PI |
| chunking | tokenization; learned phrase representations | exists |
| complex span → fluid intelligence | none established | open |
| SOB-CS removal (forget by removing, not decaying) | explicit eviction; DeltaNet's erase term | partial |
| heuristics and biases | LLM cognitive-bias studies (anchoring, framing) | active research |

## What mainstream AI already shows

- LLMs exceed human span norms on many WM tasks but without the human correlation to other executive functions (arXiv 2504.02789) [V]. Strong storage, weak control.
- N-back failures may be task-format confusion, and in-context n-back can be solved by lookup (2025 papers) [V]. The cognitive tasks need redesign for models that never forget in-window.
- Lost-in-the-middle is a serial-position curve.

## Where it falls short

1. **No focus/direct-access structure.** Attention can attend to anything, so there is no privileged small set. That makes it robust (nothing is "dropped") but costly and distractible at length (context rot).
2. **No removal.** Items stay until the window ends. Cognitive psychology's best account of resisting interference (removal of the no-longer-relevant, SOB-CS) has no default counterpart.
3. **The retro-cue is the right test, and LLMs are not tested on it properly.** A fair version must evict or compress the cache between the cue and the probe, otherwise lookup solves it.

## Built conventionally

- **Three-tier memory in a transformer:** one *focus* slot token (operand), K ≈ 4 *direct-access* slot tokens attended by every layer, and the bounded KV cache as activated storage. Entry to tiers by learned scores (`10-affective.md`).
- **Removal head:** an eviction score per slot, trained so that removing stale items lowers interference loss.
- **Activity-silent mode:** Gated DeltaNet state as the silent store, with "pings" (queries) that bring items back into slot tokens.

## Benchmarks in ML form (CWM)

| CWM task | ML version | Key manipulation |
|---|---|---|
| `retrocue(P, D, pre)` | key–value pairs, cue, distractors, query, in a model with a **capped cache** or a recurrent model | cue before vs after distractors; cache cap < D |
| `dms(sim, D)` | same/different with similar distractors | similarity-based interference |
| `pi(k)` | repeated category trials, then a switch | release from PI |
| `change(n, D)` | change detection | Cowan's K from hit/false-alarm rates |
| `serial(L)` | ordered recall | lag-CRP of errors |

All five already exist as token generators in spirit (bAbI, MQAR, needle tasks), but none compute K, lag-CRP or d′. Adding the PSY-R readout is the cheap upgrade.
