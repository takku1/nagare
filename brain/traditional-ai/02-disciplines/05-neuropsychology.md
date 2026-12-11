# Neuropsychology → traditional AI

Source: `../../neuropsychology/` (memory disorders, attention and awareness, language/perception/action, executive, computational neuropsychology). Spec: LPH (lesion protocol harness). First result: NB1.

## Translation table

| Concept | Traditional AI equivalent | Status |
|---|---|---|
| lesion study | ablation (zero a head, neuron, layer); activation patching | exists, widely used |
| double dissociation | ablate A → task 1 fails, task 2 spared; ablate B → the reverse | used informally in interpretability |
| H.M. amnesia (no new storage, span intact) | block KV writes / DeltaNet writes after encoding; recurrent state intact | the NB1 probe |
| K.F. (span impaired, LTM learning intact) | wipe recurrent state / memory tokens; storage writes intact | NB1's other arm |
| neglect, blindsight (processing without report) | features decodable in activations but not used by the output head | the probing vs causal-use debate |
| covert recognition | probe accuracy above chance with behavioural chance | same |
| perseveration (three types) | repetition loops in generation (Holtzman et al. 2020); stuck reasoning | observed |
| goal neglect (rule known, not used) | instruction following decays over long contexts; "knows but does not apply" | observed |
| anosognosia (unaware of deficit) | confident errors; poor meta-d′ | observed |
| confabulation (reality-filter failure) | hallucination; using stale memories as current | **observed; the currency tag is missing** |
| Bullinaria & Chater: dissociations from one homogeneous net | interpretability illusions; ablation effects that are artifacts of distributed codes | known risk, rarely controlled |
| single-case statistics (Crawford–Garthwaite) | none standard | **missing** |

## What mainstream AI already does

- **Causal interventions** are core interpretability tools: ablation, activation patching, causal tracing (Meng et al. 2022), path patching [K].
- **Amnesic probing** (Elazar et al. 2021) [K] tests whether a decodable property is *used*: remove it and watch behaviour. It is the neuropsychological "decodable ≠ effective" distinction.
- **Model editing and unlearning** are deliberate lesions of storage.

## Where it falls short

1. **No null control discipline.** Interpretability rarely tests whether random lesions of matched size produce "dissociations" at a false-positive rate (LPH S3). Bullinaria & Chater (1995) showed they can in one homogeneous network.
2. **No single-case statistics.** A lesioned model is one "patient"; the right comparison is against a distribution over seeds, with Crawford–Garthwaite tests, not against one intact model.
3. **Decodable / effective / reportable** are rarely measured on the same content.
4. **Currency.** Stale-memory errors in agents (a 2026 paper finds recall without lifecycle management hurts performance) [V] are confabulation in clinical terms. The fix the clinic suggests is a tag on each held item: is this about now?

## Built conventionally: LPH for transformers

```python
lesion(model, kind, fraction, seed)  # forward hooks
  kind ∈ {kv_write_off,      # storage: drop new KV entries / DeltaNet writes (H.M.)
          kv_erase,          # erase existing cache entries
          state_wipe,        # zero recurrent state / memory tokens at segment boundary (K.F.)
          gate_open,         # force forget/entry gate to 0 (always load)
          gate_stuck,        # force gate to 1 (never update)
          evict_off,         # disable eviction head (release lesion)
          monitor_off,       # zero the monitor head's input to gates
          head_ablate,       # zero named attention heads
          gain_scale}        # scale logits / temperature
run_battery(model, hooks, tasks) -> accuracy, d′, c, error types
call_dissociation(intact_seeds, lesioned_A, lesioned_B, tasks)  # Crawford–Garthwaite
```

`../04-evaluation/02-lesions-and-readouts.md` gives the full protocol. `../code/hpt.py` implements a subset of these lesions on the reference model.

## Benchmarks in ML form

| Test | ML version |
|---|---|
| NB1 | kv_write_off vs state_wipe on a retro-cue task; expect a classical dissociation if the model has both carriers |
| D-series | each lesion kind × the fixed battery (`../04-evaluation/01-benchmark-map.md`) |
| null control | random head/neuron lesions of matched size; dissociation rate ≤ α |
| currency | inject a stale but plausible memory; measure use rate with and without a currency feature |
