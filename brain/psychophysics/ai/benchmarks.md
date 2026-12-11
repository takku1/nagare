# Phase B: psychophysical benchmarks and readouts

These are mostly **measurement protocols** applied to existing Nagare tasks. They add analyses, not new architecture.

**PB1 SDT readout.**
- **Input:** any binary probe (change vs no change; old vs new).
- **Readout:** d′ and c from hit and false-alarm rates, with a z-ROC from graded logits.
- **Tests:** PP1.

**PB2 Psychometric function.**
- **Input:** a graded stimulus difference (for example, noise level on the value token, or the number of distractors).
- **Readout:** Ψ fitted with α, β, γ and λ.
- **Tests:** PP12.

**PB3 Confidence calibration and meta-d′.**
- **Input:** any task.
- **Readout:** the model's confidence (max softmax, or the monitor output) vs correctness. Report the calibration curve, type-2 ROC, meta-d′ and M-ratio.
- **Tests:** PP3, PP4.

**PB4 DDM signatures without imposed thresholds.**
- **Input:** a stimulus of graded strength; read the output at every think step.
- **Readout:** the step at which the argmax stabilizes ("settle time") vs strength. Look for RT skew, slow errors, and a speed–accuracy curve when think steps are truncated.
- **Tests:** PP5.

**PB5 Hick.**
- **Input:** set size n of candidate answers.
- **Readout:** settle time vs log₂(n+1).
- **Tests:** PP7.

**PB6 Temporal weighting kernel.**
- **Input:** evidence tokens over time with random fluctuations.
- **Readout:** a reverse-correlation kernel: primacy (inhibition) vs recency (leak) vs flat (a perfect integrator).
- **Tests:** PP8.

**PB7 Cue combination.**
- **Input:** two noisy tokens carrying the same value, with different noise levels; plus a large-conflict condition.
- **Readout:** weights vs 1/σ²; combined accuracy vs single-cue accuracy; segregation under large conflict.
- **Tests:** PP9.

**PB8 Adaptation aftereffect.**
- **Input:** a long run of one token class, then ambiguous probes.
- **Readout:** a bias shift away from the adapter (the aftereffect) and improved discrimination near it.
- **Tests:** PP11.
