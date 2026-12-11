# The regime map as hyperparameters

`../../UNDERLYING-ANALYSIS.md` §4 gives each machine parameter an optimum and two failure directions, matched to clinical regimes. This file maps each one to an HPT control (`../code/hpt.py`), the LLM symptom it should produce, and how to sweep it.

## The table

| Machine parameter | HPT control | Too low → | Too high → | LLM symptom (low / high) | Clinical (brain/) |
|---|---|---|---|---|---|
| entry threshold τ | `cfg.tau` | every candidate enters; slots churn | nothing enters | distraction, prompt-injection capture / ignores new instructions | mania, ADHD / retardation |
| barrier ΔU | gate temperature `cfg.gate_temp` (low = sharp, saturated gates); forget-gate bias | leaky, noisy holds | latched, hard to update | drops constraints mid-answer / stuck on first reading | NMDA-like leak / perseveration |
| release threshold τ_r | `release_bias` | premature release | nothing released | forgets the goal / repeats or re-asserts corrected content | — / rumination, OCD |
| change threshold κ | reset detector threshold (affective spec; not yet in reference code) | resets too often | stale holds | treats every turn as new / uses outdated facts | autism-like volatility / confabulation-like staleness |
| precision (gain on ε) | surprise gain `surprise_w`, β₀ | ignores input in storage | writes noise | fails to learn in context / over-fits to noisy context, hallucination | — / aberrant salience |
| value gain in VoH | VoH logit scale | salience policy | — | generic, goal-insensitive answers | anhedonia |
| coupling (integration) | readout attention over slots (temperature / dropout on slot keys) | slots used one at a time | — | locally fluent, globally inconsistent output | Spaltung |
| occupancy cost β | `L_cost` weight | uses all slots always | holds nothing | context bloat / amnesia-like | — |
| window w | `cfg.w` | no retention | w ≥ episode (no need for slots) | postdiction failures / slots never trained | — |

Sampling temperature at decoding is a separate, familiar gain control. Its inverted U (repetition at low, incoherence at high) is the one regime curve every LLM practitioner already knows.

## Sweep protocol

For each control, holding the others at the healthy setting θ\*:

1. 7 log-spaced values spanning two orders of magnitude around θ\*.
2. ≥ 5 seeds per value (models trained per setting where the control is a training hyperparameter; inference-time where it is a threshold).
3. Run the HPM-RS battery in ML form: G4-distract, Switch, Context-reset, Future-need, Integrate (`../02-disciplines/12-computational-psychiatry.md`).
4. Report accuracy and the **error-type profile** per setting: intrusions, perseverations, swaps, omissions, stale uses.

**Pass (brain/ prediction):** each control shows a non-monotone accuracy curve (inverted U) and the predicted symptom at each extreme. A monotone curve for τ, ΔU or κ falsifies §4 (`../../UNDERLYING-ANALYSIS.md` §7, item 4).

## Diagnosing a deployed model

Run backwards: from an observed failure profile in transcripts, infer which control is off.

| Observed | Likely control | First fix |
|---|---|---|
| repetition loops, re-asserting corrected claims | release too weak / barrier too deep | lower release bias; raise gate temperature |
| following the most recent salient text over the instruction | τ too low; salience in VoH | raise τ; retrain VoH on goal-conditioned labels |
| forgetting the user's constraint after many turns | barrier too shallow or occupancy cost too high | raise forget bias; lower β |
| using outdated facts as current | no currency / κ too high | add reset detector; age term in release |
| inconsistent across a long answer | coupling low | sharpen readout over slots |

This is HPM-RS S4 (parameter recovery) turned into an operations tool.
