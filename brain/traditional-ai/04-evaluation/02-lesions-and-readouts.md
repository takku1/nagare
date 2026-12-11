# Lesions and readouts for conventional models

LPH (`../../neuropsychology/ai/spec.md`) and PSY-R (`../../psychophysics/ai/spec.md`) applied to transformers, SSMs and the HPT.

## 1. Lesions as forward hooks

| LPH kind | Transformer | SSM / Gated DeltaNet | HPT (`../code/hpt.py`) |
|---|---|---|---|
| storage write off (H.M.) | stop appending to the KV cache after encoding, keep the window | set β_t = 0 (no writes) after encoding | `Lesions(kv_write_off=True)` |
| storage erase | delete named KV entries | zero S | zero `state.S` |
| presence wipe (K.F.) | zero the residual carried by memory tokens / segment state | zero h_t at a boundary | `Lesions(state_wipe_at=t)` |
| gate open | — | force α_t = 0 (always overwrite) | `Lesions(gate_open=True)` |
| gate stuck | — | force α_t = 1, β_t = 0 | `Lesions(gate_stuck=True)` |
| release off | disable eviction | — | `Lesions(evict_off=True)` |
| monitor off | — | — | `Lesions(monitor_off=True)` |
| head ablation | zero named heads | zero channels | zero readout heads |
| gain scale | scale logits | scale Δ | scale gate temperature |

## 2. The causal presence test

For content c at step t:

1. Build matched pairs of episodes differing only in c (c vs c′).
2. **Clamp the query channel**: replace the queries that could address c (all attention queries at t, or the storage read q_t) with the queries from a control episode.
3. Measure the logit difference at t between the c and c′ episodes.
4. c is **present** if the difference stays above noise with the query clamped; **stored** if it vanishes.

In the HPT this separates slots from S (stored: read only through q_t). In a plain transformer, expect in-context items to come out as stored.

**Caveat on the reference HPT.** Its readout also reaches slots through attention, so presence there is *graded*: with the query clamped, each slot still gets weight ≈ 1/(w + K + 1), against ≈ 1/T for an item in a full cache. Slots also reach the gates keylessly through the monitor and VoH heads. A strictly keyless variant adds a projection of the slot contents straight into the residual (`y += W_h · vec(H)`). Which variant passes the test better is an experiment, not a given.

## 3. Dissociation statistics

- ≥ 20 intact seeds (or, for a single pretrained model, ≥ 20 random lesion samples of the same size as the controlled distribution).
- Lesion fractions f ∈ {0.1, 0.25, 0.5, 0.75}, k ≥ 10 samples each.
- Crawford–Howell t and the Bayesian standardised difference test (Crawford & Garthwaite 2005) against the intact distribution.
- **Null control (mandatory):** random lesions of matched size must not produce classical double dissociations above α. Interpretability work usually skips this; Bullinaria & Chater (1995) showed homogeneous networks can fake dissociations.

## 4. Decodable / effective / reportable

For one content c, report three numbers on the same episodes:

| Level | Measure | Tool |
|---|---|---|
| decodable | probe d′ on the state | linear probe with control task (Hewitt & Liang 2019) |
| effective | behaviour change when c's direction is removed | amnesic probing (Elazar et al. 2021); key-clamp test |
| reportable | the model's answer about c, with confidence | output d′ and meta-d′ |

Dissociations between these levels are the ML versions of blindsight (decodable, not reportable) and goal neglect (decodable, not effective).

## 5. PSY-R inputs for LLMs

| PSY-R input | LLM source |
|---|---|
| logits, labels | answer-option logits |
| strength | delay D, distractor similarity, needle depth, nesting depth |
| conf | max softmax; verbalised confidence; P(True); the HPT reliability head |
| steps | logit lens per layer; answer extracted per reasoning step |

Outputs: d′, c, psychometric curve, meta-d′, M-ratio, ECE, settle time, EZ-diffusion parameters, evidence kernel. Per the 2026 preprints [V], vary temperature to confirm it moves c without moving d′ or meta-d′; if it moves meta-d′ the readout is confounded.

## 6. The NB1 pair in ML form, worked

Task: retro-cue with P = 3 pairs, D distractors, w = 8.

| Arm | storage lesion | presence wipe at cue+1 | Expected (if the model uses both carriers as designed) |
|---|---|---|---|
| intact | — | — | high |
| A | ✓ | — | high at all D if the cued item was latched; at D ≤ w also from retention |
| B | — | ✓ | recall only via storage with a key; low if the query does not name the item |
| A + B | ✓ | ✓ | chance |

A classical double dissociation between A and B, with the null control passing, says the model has two carriers. A plain transformer should fail arm A at any D > w with a capped cache, and pass arm B (it was storage all along).
