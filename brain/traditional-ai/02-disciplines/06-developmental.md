# Developmental psychology → traditional AI

Source: `../../developmental/` (infant cognition, learning mechanisms, concepts, executive and metacognition, developmental models). Spec: CUR (curriculum runner) + DB1 (A-not-B).

## Translation table

| Concept | Traditional AI equivalent | Status |
|---|---|---|
| ordered acquisition (hold → select → compose → regulate) | curriculum learning (Bengio et al. 2009); staged pretraining → SFT → RL | exists |
| stage transitions from continuous learning | phase changes: induction heads (Olsson et al. 2022), grokking (Power et al. 2022), emergent abilities | observed; whether "emergence" is real is debated (Schaeffer et al. 2023) |
| statistical learning from birth | self-supervised pretraining | exists |
| habituation = delta rule on surprise | prediction-error learning; loss-weighted sampling | exists |
| Goldilocks attention (intermediate surprisal) | learning-progress curiosity (Oudeyer); prioritised replay | exists in RL |
| scaffolding, fading the oracle | teacher forcing → scheduled sampling (Bengio et al. 2015); hint annealing; distillation | exists |
| A-not-B error | prior-dominated responses after many A trials; in-context pattern lock-in | analogous, rarely tested |
| DCCS (knows rule, applies old one) | instruction following against strong in-context precedent | observed |
| looking vs reaching (measure-demand dissociation) | probe accuracy vs behavioural accuracy | exists as method |
| object permanence | video models tracking occluded objects; world-model benchmarks | exists |
| DFT self-sustained peaks | self-sustaining activity in trained RNNs | exists |
| critical periods | early training dynamics fix representations (Achille et al. 2019, "critical learning periods in deep networks") | **observed in ML** [K] |

## What mainstream AI already shows

- **Critical periods exist in deep nets** [K]: a deficit early in training (blurred inputs) causes lasting damage that later normal training does not undo, like amblyopia.
- **Abrupt capability onset** inside smooth loss curves (induction heads) matches the "stage from continuous learning" account.
- **Interleaving to avoid forgetting**: replay of earlier-stage data during later stages is standard in continual learning and in pretraining mixtures.

## Where it falls short

1. Curricula in ML are ordered by *difficulty*, not by *control function*. brain/ predicts the right order is by mechanism: holding before selection before composition (C0–C7).
2. The A-not-B critical delay Δ\* is a precise, cheap test that ML has not adopted. It discriminates leaky holding (finite Δ\*, falling with n_A) from latched holding (Δ\* = ∞).
3. Oracle fading is done for decoding stability (scheduled sampling), not to transfer relevance judgments from labels to an internal VoH head.

## Built conventionally

**Curriculum for an HPT** (`../03-architecture/02-training-recipe.md`):

| Stage | Trains | Data | Exit criterion |
|---|---|---|---|
| C0 | storage (S writes) | key–value binding, no distractors | binding ≥ 0.95 |
| C1 | hold | retro-cue with explicit "hold" token (oracle) | B1 at D = 32 ≥ 0.9 |
| C2 | hold, oracle faded | same, cue token strength annealed to 0 | same without cue |
| C3 | select (VoH) | future-need episodes with supervised use labels | AUC ≥ 0.9 |
| C4 | select, label faded | labels → distilled future attention → task reward | AB2 holds |
| C5 | release | context switches; stale items | false-hold rate < 5% |
| C6 | compose | chain(k) over held items | p^k slope near intact p |
| C7 | regulate (monitor) | occupancy and currency targets | meta-d′ / d′ > 0.5 |

Interleave 20% of earlier-stage batches. Log Δ\* on DB1 at every checkpoint to catch the bifurcation where holding becomes latched.

## Benchmarks in ML form

| Test | ML version |
|---|---|
| DB1 A-not-B | n_A trials of key → A, then key → B, D distractors, query; fit Δ\*(n_A) |
| measure-demand dissociation | probe on state vs output accuracy over training; different "ages of competence" |
| stage attribution | each curriculum stage's capacity appears at that stage, not before |
