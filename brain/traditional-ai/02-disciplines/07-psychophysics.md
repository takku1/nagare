# Psychophysics → traditional AI

Source: `../../psychophysics/` (signal detection, decision dynamics, integration and adaptation). Spec: PSY-R readout layer.

## Translation table

| Concept | Traditional AI equivalent | Status |
|---|---|---|
| d′ (sensitivity) | AUROC of the logit on a binary task (AUC = Φ(d′/√2) under equal-variance Gaussians) | exists as AUROC |
| criterion c (bias) | decision threshold; temperature and prior shift | exists, rarely reported separately |
| psychometric function | accuracy vs difficulty curves | exists |
| zROC slope | unequal-variance evidence; rarely used | missing |
| meta-d′, M-ratio | metacognitive sensitivity of confidence; 2025–26 LLM preprints [V] | **arriving** |
| Peirce–Jastrow confidence = c·log(p/(1−p)) | softmax confidence; temperature scaling (Guo et al. 2017) | exists |
| calibration | ECE, reliability diagrams | exists |
| drift-diffusion model, SPRT | adaptive computation (ACT, PonderNet), early exit, confidence-based halting; self-consistency | exists |
| settle time | number of reasoning tokens / layers until the answer stabilises | measurable (logit lens across steps) |
| Weber–Fechner, log codes | log-spaced number and time representations in models [DEBATED for LLMs] | open |
| scalar timing | none standard | missing |
| reverse correlation / psychophysical kernel | attribution methods (integrated gradients); per-token evidence weights | exists in other names |
| adaptation, aftereffects | none in frozen models; in-context adaptation to distribution shift | weak |

## What mainstream AI already does

- **Calibration research** is mature: modern LLMs are fairly calibrated on multiple choice before RLHF and often less after [K].
- **Signal-detection metacognition for LLMs** (2025–26) [V]: meta-d′ and M-ratio separate *what the model knows* from *how well it tracks what it knows*; models can rank in opposite orders on calibration vs M-ratio; temperature shifts the criterion, not the sensitivity; verbalised-confidence scale format changes measured efficiency. Introspection claims remain contested [V].
- **Adaptive computation** is the DDM idea: spend more steps on hard inputs and stop at a bound.

## Where it falls short

1. **Sensitivity and bias are rarely split.** "Hallucination rate" mixes low d′ (cannot tell) with a liberal criterion (answers anyway). PSY-R splits them, which says whether to fix knowledge or the abstain threshold.
2. **No psychometric reporting.** Benchmarks report one accuracy at one difficulty, not curves.
3. **Holding defined operationally.** brain/ says held content keeps d′ > 0 after a delay. LLM long-context work reports recall rates, not d′ curves over delay.

## Built conventionally: PSY-R for any model

`psyr.analyze(logits, labels, strength=None, conf=None, steps=None)` as in the brain/ spec, with ML sources for each input:

| Input | Where it comes from in an LLM |
|---|---|
| logits, labels | answer-token logits on binary or multiple-choice items |
| strength | a difficulty knob: delay D, distractor similarity, needle depth |
| conf | max softmax; verbalised confidence; a trained confidence head; P(True) (Kadavath et al.) |
| steps | per-layer logit lens, or per-reasoning-step answer extraction |

Outputs: d′, c, psychometric fit, meta-d′, M-ratio, ECE, settle time, EZ-diffusion (v, a, T_er), evidence kernel.

**Monitor link.** In the HPT (`../03-architecture/01-held-present-transformer.md`), the monitor head outputs a per-slot reliability estimate. Its quality is scored as type-2 SDT: M-ratio of slot reliability against actual recall from that slot.

## Benchmarks in ML form

- Delay-indexed d′ curves on retro-cue (holding as d′ > 0 after D).
- Criterion shift under temperature, prompt framing ("only answer if sure") with d′ held fixed.
- Meta-d′ of the monitor head vs meta-d′ of verbalised confidence.
