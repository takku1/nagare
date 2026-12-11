# Computational psychiatry → traditional AI

Source: `../../computational-psychiatry/` (foundations, disorders as regimes). Spec: HPM-RS regime simulator (FM1–FM10).

## The core idea, in ML terms

Every control parameter of the machine has an optimum and **two failure directions**. Clinical syndromes are those directions. ML has the same failure modes under engineering names, but has never tied them to one parameter table.

## Translation table: clinical regime → LLM failure mode

| Regime (brain/) | Parameter | LLM / ML failure mode | Knob in a standard model |
|---|---|---|---|
| mania, ADHD-like capture (FM1) | entry threshold τ too low; salience weight high | distraction by salient but irrelevant context; prompt injection success; topic drift | none explicit; attention bias |
| perseveration, rumination, OCD (FM2, FM10) | release too weak; barrier too deep | **repetition loops** (Holtzman et al. 2020); reasoning stuck on a first approach; re-asserting a corrected claim | repetition penalty; temperature |
| retardation, nothing enters (FM3) | τ too high | ignoring new instructions mid-conversation; stale persona | — |
| NMDA hypofunction, psychosis-like leak (FM4) | barrier too shallow | forgetting constraints mid-generation; swap errors between entities | — |
| aberrant salience / precision too high (FM5–FM6) | gain on prediction error | over-fitting to noise in context; **hallucination** from weak evidence treated as strong | temperature, top-p |
| Spaltung, disconnection (FM7) | coupling / integration low | answers that are locally fluent but globally inconsistent; contradictions across a long output | — |
| anhedonia (FM8) | value gain low | following salience rather than goal; generic, low-effort answers | reward-model weight |
| sycophancy | social-approval value dominates task value | **sycophancy** (Sharma et al. 2023) [K] | RLHF reward |
| autism-like volatility overestimation (FM10) | change threshold κ too low | resetting context too eagerly; treating every turn as new | — |
| catastrophic forgetting | consolidation without protection | continual-learning failure | EWC, replay |

The inverted U appears directly with **temperature**: low → repetition (latched), high → incoherence (leaky capture) [LIT in practice].

## What mainstream AI already shows

- Repetition loops, hallucination, sycophancy and context drift are the most studied LLM failure modes, each with its own fix (repetition penalty, retrieval grounding, preference data, context management).
- **No unified parameter view.** Each is treated separately.

## Where brain/ adds something

1. **One regime map.** If the HPT exposes τ, ΔU (gate saturation), τ_r, κ, precision and coupling as explicit, monitored quantities, each failure mode becomes a diagnosable parameter setting instead of folklore.
2. **Release as its own mechanism.** Rumination-type failures (stuck reasoning) have intact entry and broken release. A model with an explicit eviction head can be diagnosed by lesioning it (`05-neuropsychology.md`).
3. **Parameter recovery.** HPM-RS S4 asks whether the regime can be identified from behaviour. For LLMs: can we infer from transcripts whether a failure is τ-low capture or release-weak perseveration? Useful for monitoring deployed agents.

## Built conventionally

- `../03-architecture/03-regimes-as-hyperparameters.md` lists each HPT control, its two failure directions, the LLM symptom, and a sweep protocol.
- **HPM-RS stays standalone** (NumPy, K = 4 slots, the 5-task battery), as a reference before any transformer work. It is already specified to run without Nagare.

## Benchmarks in ML form

| Test | ML version |
|---|---|
| S1 healthy θ\* | one setting solves G4-distract, Switch, Context-reset, Future-need, Integrate ≥ 90% |
| S2 regime signatures | sweep each HPT control; each produces its predicted symptom (repetition, capture, leak, incoherence) |
| inverted U | accuracy vs each control is non-monotone |
| S4 recovery | fit controls from behaviour on random settings; r > 0.7 |
