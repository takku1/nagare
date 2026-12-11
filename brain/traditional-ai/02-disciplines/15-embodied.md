# Embodied cognition → traditional AI

Source: `../../embodied/`. Spec: CL (closed-loop environment harness).

## Translation table

| Concept | Traditional AI equivalent | Status |
|---|---|---|
| "the world is its own best model" (Brooks) | reactive policies; re-querying tools instead of remembering | exists |
| re-sample vs hold | RAG / tool call vs long context; agents re-reading files | **live engineering tradeoff** |
| action-conditioned prediction | world models (Dreamer, MuZero); action-conditioned video models | exists |
| sensorimotor contingencies | forward / inverse dynamics models; JEPA | exists |
| external memory (marks, notes) | scratchpads, CoT, agent memory files, TODO lists | exists |
| active inference: pragmatic + epistemic value | RL with information-gain exploration bonuses | exists |
| morphological computation | robot design; sim-to-real | robotics |
| occlusion and object permanence | video world-model benchmarks; robot tracking | exists |

## What mainstream AI already shows

- **Agents prefer re-sampling.** Coding agents re-read files instead of holding them; RAG re-fetches instead of storing in weights. When re-sampling is cheap, nothing should be held, which is the embodied condition in `../../UNDERLYING-ANALYSIS.md` §3.3.
- **Chain of thought is external memory.** Writing tokens and reading them back moves holding into the environment (the context), with storage-style lookup.
- **World models** learn action-conditioned protention.

## Where it falls short

1. **The cost of re-sampling is rarely modelled.** Agents call tools without an explicit cost, so they never learn when holding would be cheaper.
2. **Fair tests of internal holding must make re-sampling costly** (EM4). Most memory benchmarks let the model re-read the whole context, so they cannot detect internal holding.
3. **External memory confounds credit.** If a model writes notes, its "memory" result says nothing about its internals (EM8 control).

## Built conventionally: CL environments as gym tasks

| Env | ML form | What it tests |
|---|---|---|
| `occlude` | track a target on a ring; occluded for D steps | holding + protention |
| `look` | cue shown once; LOOK costs c | learn the hold-vs-resample boundary as c varies |
| `contingency` | hidden action→observation permutation | action-conditioned prediction |
| `marker` | PLACE leaves a persistent mark in observations | external memory use; must be controlled for |

Wrap any model (HPT, transformer, SSM) as a policy (logits → action), train with PPO or imitation of the oracle.

**The VoH link.** In `look`, the analytic optimum holds iff VoH > 0, i.e. when the re-sample cost c exceeds the holding cost. Sweeping c gives a *decision boundary* that a model with a learned VoH head should track and a full-context transformer cannot express (it holds everything in context for free). For a fair comparison, charge the transformer per KV entry kept.

## Benchmarks in ML form

- `look` boundary: P(LOOK) vs c; fitted switch point vs analytic.
- `occlude` error vs D for HPT, SSM, capped-cache transformer.
- `marker` control: report every holding result with markers on and off.
