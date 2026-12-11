# Affective science → traditional AI

Source: `../../affective/` (reward and learning, neuromodulation and decision). Spec: VoH-ρ (value-of-holding relevance head) + modulator split.

## Translation table

| Concept | Traditional AI equivalent | Status |
|---|---|---|
| dopamine RPE | TD error δ | identical |
| wanting vs liking | value / Q estimate vs reward | exists |
| relevance appraisal | learned importance / retention scores | arriving (learned KV eviction) |
| value of information (Howard 1966) | expected information gain; active learning; exploration bonuses | exists |
| PBWM (BG gates PFC by RL) | entry gating trained by REINFORCE / actor–critic; KV Policy's per-head RL rankers [V] | **arriving** |
| expected value of control (EVC) | cost-sensitive computation (ACT ponder cost) | partial |
| Doya's map: DA δ, 5-HT γ, NE β, ACh α | TD error, discount, temperature, learning rate | exists as fixed hyperparameters |
| NE reset on unexpected uncertainty | change-point detection; resetting recurrent state at document boundaries | partial |
| NE inverted U (Yerkes–Dodson) | temperature sweep: too low → repetition, too high → incoherence | **observed** |
| habit vs goal arbitration | model-free vs model-based RL arbitration (Daw et al. 2005) | exists in RL |
| interoception | self-state features (token budget, context fill) | missing in models |

## What mainstream AI already shows

- **Entry as a learned, value-driven decision is arriving** through KV-cache research: retention scores distilled from future attention (TRIM-KV) and RL rankers trained on downstream quality (KV Policy) [V]. Both are PBWM-shaped.
- **Surprise for storage:** Titans writes to memory in proportion to gradient surprise and skips predictable tokens [V]. That is the brain/ assignment of surprise to S writes.
- **Temperature's inverted U** is folk knowledge in sampling.

## Where it falls short

1. **One signal does every job.** In a standard LLM nothing distinguishes *what to learn* (surprise), *what to keep* (value) and *when to reset* (unexpected uncertainty). Titans uses surprise; eviction uses importance; neither has a reset signal.
2. **Modulators are constants.** Learning rate, temperature and discount are set per run, not per step.
3. **p_use without labels.** The hard problem. The KV work hints at an answer: future attention mass as a self-supervised target.

## Built conventionally: VoH head + three modulators

```
ρ_t(i)   = σ(MLP([z_t, g_t, x_i]))          value of holding item i (z: state, g: goal embedding)
entry    = ρ_t(i) > max(τ, min_k ρ(slot_k))  replace the weakest slot (Belady under uncertainty)
η_t      = η₀·σ(w·ε_t²)                      storage write gain from surprise ε (Titans-like)
reset_t  = 1[KL(p_t ‖ p_{t−1}) > κ]          release slots tagged with the old context
gain_t   ∝ 1 / σ̂²(input)                    reliability weighting at entry
```

**Training ρ, three routes in order of label cost:**

1. **Supervised:** label 1 if item i is queried later in the episode (synthetic tasks only).
2. **Distilled (self-supervised):** label = the attention mass a full-context teacher puts on item i over the next T steps, or the loss increase when i is masked. Works on any text. This is how TRIM-KV trains [V].
3. **RL:** entry and eviction as actions; reward = downstream task success minus a slot cost (PBWM, KV Policy).

## Benchmarks in ML form

| Test | ML version |
|---|---|
| R1 | ρ ranks needed over unneeded items, AUC > 0.9 (AB2 future need) |
| R2 dissociation | rare high-surprise tokens never queried: high η, low ρ |
| R3 reset | change detector fires within 3 steps of a mapping switch; < 5% false alarms |
| temperature U | sweep temperature; accuracy peaks in the middle; repetition at low, incoherence at high |
