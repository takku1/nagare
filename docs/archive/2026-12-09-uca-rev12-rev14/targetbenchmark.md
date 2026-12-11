For the geometric phasor fabric, I would establish a **frontier AI performance target sheet** independently of the architecture. It shouldn't matter whether we're using phasors, transformers, recurrent networks or computationally caffeinated space dust.

We want measurable targets that, if achieved together, would make the system a serious competitor to leading AI models.

I'd separate this into three categories:

- **Capability:** Can it solve problems better than frontier AI?
- **Efficiency:** Can it achieve equivalent capability with fewer computational resources?
- **Architectural capability:** Can it do things conventional AI struggles with, such as persistent learning, internal rehearsal and adaptive organization?

The numbers below should be treated as ambitious engineering targets, not claims that achieving any individual score guarantees overall superiority.

# **1. Frontier intelligence benchmarks**

These are approximate reported frontier scores as of December 2026, drawn from current benchmark aggregators. The target column is what I would set for our architecture. Evaluation protocols must be matched before claiming superiority.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.superintelligence.com.au\&sz=32)

Hypercraft Superintelligence+2



### **Current frontier vs. our target**

Reported frontier

Our target

GPQA Diamond

97%

99%

Humanity's Last Exam

55%

65%

ARC-AGI-2

96%

99%

FrontierMath

95%

98%

SWE-bench Verified

84%

92%

FrontierSWE

70%

85%

SWE-bench Pro

93%

97%

Terminal-Bench

84.7%

95%

SimpleQA Verified

94%

98%

SimpleBench

94.9%

98%

| Benchmark               | Target | Measures                           |
| ----------------------- | ------ | ---------------------------------- |
| GPQA Diamond            | ≥99%   | Scientific reasoning               |
| Humanity's Last Exam    | ≥65%   | Expert multidisciplinary knowledge |
| ARC-AGI-2               | ≥99%   | Abstract reasoning                 |
| FrontierMath, tiers 1–3 | ≥98%   | Advanced mathematics               |
| AIME                    | 100%   | Mathematical problem-solving       |
| SWE-bench Verified      | ≥92%   | Software engineering               |
| SWE-bench Pro           | ≥97%   | Complex software engineering       |
| FrontierSWE             | ≥85%   | Extended engineering tasks         |
| Terminal-Bench          | ≥95%   | Computer operation                 |
| SimpleQA Verified       | ≥98%   | Factual accuracy                   |
| SimpleBench             | ≥98%   | Common-sense reasoning             |

Several of these benchmarks are approaching saturation. Fresh private tasks and newer benchmark generations will be essential by the time we reach Stage 5.

# **2. Fundamental computational substrate**

These are the metrics we can start pursuing **right now**, without building a full language model.

| Metric                                | Minimum target | Stretch target |
| ------------------------------------- | -------------- | -------------- |
| Delayed recall, 120 steps             | 99%            | 100%           |
| Delayed recall, 1,024 steps           | 95%            | 99.9%          |
| Delayed recall, 16,384 steps          | 90%            | 99%            |
| Associative binding, 4 pairs          | 99%            | 100%           |
| Associative binding, 16 pairs         | 95%            | 99%            |
| Associative binding, 64 pairs         | 90%            | 99%            |
| Swap-twin pair-correct                | 95%            | 99.9%          |
| Single transformation                 | 99%            | 100%           |
| Unseen transformation composition     | 95%            | 99%            |
| Two-hop retrieval                     | 99%            | 100%           |
| Ten-hop retrieval                     | 90%            | 99%            |
| Generalization to 2× training length  | 95%            | 99%            |
| Generalization to 10× training length | 85%            | 95%            |
| Seed reliability                      | 95%            | 100%           |
| Numerical divergence rate             | 0%             | 0%             |

Binding capacity must be measured at multiple state sizes. Otherwise, we could simply brute-force capacity by increasing the number of units.

# **3. Language modeling**

The goal here is to outperform transformers as a computational architecture, independently of how much knowledge we train into the model.

| Metric                                  | Minimum target    | Stretch target |
| --------------------------------------- | ----------------- | -------------- |
| Held-out language modeling loss         | Match transformer | 15% lower      |
| Bits per byte                           | Match transformer | 15% lower      |
| Training tokens to equivalent loss      | 0.5×              | 0.1×           |
| Parameters to equivalent capability     | 0.5×              | 0.1×           |
| Training FLOPs to equivalent capability | 0.5×              | 0.1×           |
| Inference FLOPs per correct answer      | 0.5×              | 0.1×           |
| Inference throughput                    | 2×                | 10×            |
| Peak inference memory                   | 0.5×              | 0.1×           |
| First-token latency                     | 0.5×              | 0.1×           |
| Energy per correct answer               | 0.5×              | 0.1×           |

All relative to the strongest appropriately matched baseline, using the same data, hardware and evaluation conditions.

## **4. Long-context intelligence**

Not simply how many tokens we can feed the model, but how much of that information it can actually use.

| Metric                               | Minimum                     | Stretch                          |
| ------------------------------------ | --------------------------- | -------------------------------- |
| Effective context length             | 128K tokens                 | 10M tokens                       |
| RULER accuracy at 128K               | 95%                         | 99%                              |
| RULER accuracy at 1M                 | 90%                         | 99%                              |
| Needle-in-haystack retrieval         | 99%                         | 100%                             |
| Multi-needle retrieval               | 95%                         | 99%                              |
| Long-context multi-hop reasoning     | 90%                         | 98%                              |
| Resistance to irrelevant distractors | ≥95% retained accuracy      | ≥99%                             |
| Context memory growth                | Sublinear                   | Constant on bounded-memory tasks |
| Streaming computation per token      | Sublinear in history length | Constant                         |

Constant-size state cannot retain arbitrary amounts of exact information indefinitely. We should therefore distinguish effective semantic memory from lossless storage.

# **5. Learning efficiency and adaptability**

This is where I would want the fabric to fundamentally challenge conventional AI.

| Metric                                  | Minimum                | Stretch      |
| --------------------------------------- | ---------------------- | ------------ |
| Few-shot adaptation examples            | ≤10                    | 1            |
| Adaptation to a new task                | ≤100 updates           | ≤10 updates  |
| Knowledge retention after new learning  | 95%                    | 99%          |
| Catastrophic forgetting                 | ≤5 pp                  | ≤1 pp        |
| Forward transfer to unseen tasks        | +10 pp                 | +25 pp       |
| Continual learning task stream          | 100 tasks              | 10,000 tasks |
| Recovery after 10% random edge removal  | ≥90% capability        | ≥99%         |
| Recovery after distribution shift       | ≥90% capability        | ≥99%         |
| Learning compute relative to retraining | ≤10%                   | ≤1%          |
| Reusable learned structure benefit      | ≥20% compute reduction | ≥80%         |

These are proposed research targets, not established frontier leaderboard values.

# **6. Fabric-specific metrics**

These measure whether the organization of the computational material itself provides value.

| Metric                                       | Minimum  | Stretch  |
| -------------------------------------------- | -------- | -------- |
| Active coupling density                      | ≤20%     | ≤5%      |
| Adaptive vs. fixed topology benefit          | +5 pp    | +20 pp   |
| Geometric × adaptive interaction benefit     | +5 pp    | +15 pp   |
| Accuracy retained after 50% pruning          | 95%      | 99%      |
| Collective structure causal contribution     | +10 pp   | +30 pp   |
| Structure reuse across unseen contexts       | 80%      | 95%      |
| Consolidation benefit after maintenance cost | Positive | ≥5× cost |
| Collective-variable predictive accuracy      | 90%      | 99%      |
| Structural stability under perturbation      | 95%      | 99%      |
| Unnecessary internal computation reduction   | 50%      | 90%      |

The collective-variable and causal contribution metrics need task-specific definitions and matched null controls before becoming formal gates.

# **7. Internal thought and reasoning**

This is particularly important for your original theory. We want to establish that internal computation is doing meaningful work, rather than merely producing more activity.

Internally generated representations participate in further computation before an external response. Proposed mechanism, not demonstrated capability.

| Metric                                        | Minimum                | Stretch                 |
| --------------------------------------------- | ---------------------- | ----------------------- |
| Accuracy improvement from latent rehearsal    | +10 pp                 | +25 pp                  |
| Advantage over matched extra recurrent steps  | +5 pp                  | +15 pp                  |
| Internal error detection                      | 90%                    | 99%                     |
| Successful self-correction                    | 85%                    | 98%                     |
| Correct-answer preservation during reflection | 98%                    | 99.9%                   |
| Counterfactual prediction accuracy            | 90%                    | 99%                     |
| Internal planning success                     | 90%                    | 99%                     |
| Appropriate decision to stop reasoning        | 95%                    | 99%                     |
| Reasoning without external token generation   | Match verbal reasoning | Exceed verbal reasoning |
| Compute saved through selective deliberation  | 50%                    | 90%                     |

The critical comparison is against a conventional model given the same computational budget. More thinking steps alone are not an architectural breakthrough.

# **8. Functional understanding of self**

These are our experimental targets for the higher-order research program.

| Metric                                             | Minimum | Stretch |
| -------------------------------------------------- | ------- | ------- |
| Distinguish internal from external events          | 95%     | 99%     |
| Predict consequences of own actions                | 90%     | 99%     |
| Predict changes to own internal state              | 85%     | 98%     |
| Recognize own capability limitations               | 90%     | 99%     |
| Detect internal computational impairment           | 95%     | 99%     |
| Adapt behavior following internal impairment       | 90%     | 99%     |
| Temporal continuity of learned self-representation | 95%     | 99%     |
| Expected calibration error                         | ≤0.03   | ≤0.01   |
| Self-generated representation causal utility       | +10 pp  | +25 pp  |

These would be custom experimental benchmarks. There is no universally accepted frontier score for functional self-understanding, and passing these tests would not establish consciousness.

# **9. Reliability and safety**

| Metric                                   | Minimum | Stretch |
| ---------------------------------------- | ------- | ------- |
| Unsupported factual claim rate           | ≤1%     | ≤0.1%   |
| Instruction-following accuracy           | 98%     | 99.9%   |
| Correct abstention on unanswerable tasks | 95%     | 99%     |
| False abstention on answerable tasks     | ≤5%     | ≤1%     |
| Prompt injection attack success rate     | ≤1%     | ≤0.1%   |
| Tool execution accuracy                  | 99%     | 99.9%   |
| Recovery from tool failure               | 95%     | 99%     |
| Performance retained under paraphrasing  | 98%     | 99.9%   |
| Critical runtime budget violations       | 0       | 0       |

# **10. Parameter scaling milestones**

Rather than immediately trying to build a trillion-parameter model, I would establish a scaling curve.

## **10K**

params

**Fundamental substrate**

Memory, binding, transformation, composition

## **100K**

params

**Adaptive computation**

Routing, structural plasticity, relational dynamics

## **1M**

params

**Emergent organization**

Reusable structures, internal retrieval, algorithmic reasoning

## **10M**

params

**Early language modeling**

Grammar, sequence prediction, latent rehearsal

## **100M**

params

**Small general-purpose model**

Language, reasoning, continual learning

## **1B**

params

**Competitive compact model**

Compare against leading small language models

## **7B**

params

**Architecture competitiveness**

Compare against larger conventional models

## **70B+**

params

**Frontier competitiveness**

Full intelligence benchmark suite

These are proposed experimental scales, not predictions that the listed capabilities will emerge at those parameter counts.

# **11. The ultimate success criteria**

If I were writing the overarching engineering objective, I would set the following:

Frontier capability

# **≥1.0×**

Best competing AI

Computational cost

# **≤0.1×**

At equivalent capability

Parameter efficiency

# **10×**

Capability per parameter

Knowledge retention

# **≥99%**

During continual learning

Adaptive organization

# **+20 pp**

Over fixed topology

Latent reasoning

# **+15 pp**

Over matched-compute controls

Mathematically, I would frame it as a constrained multi-objective optimization problem:

\\[ \min\_\theta \left( C\_{\mathrm{train}}, C\_{\mathrm{infer}}, M\_{\mathrm{peak}}, P, E\_{\mathrm{energy}} \right) \\]

Subject to:

\\[ A_b(\theta)\ge A_b^{\mathrm{frontier}} \quad\forall b\in\mathcal B \\]

And additional constraints on reliability, continual learning, safety and adaptation.

The goal is to dominate the existing capability-resource Pareto frontier, not merely achieve a higher aggregate benchmark score.

## **12. What we should target immediately in Rev14**

For our current approximately 7,256-parameter architecture, I would prioritize these ten metrics:

| Metric                                    | Target |
| ----------------------------------------- | ------ |
| Recall120                                 | ≥99%   |
| Recall240                                 | ≥99%   |
| Binding4 pair-correct                     | ≥95%   |
| Binding16 pair-correct                    | ≥90%   |
| Transform                                 | ≥99%   |
| Held-out noncommutative composition       | ≥95%   |
| Single-hop composition                    | ≥95%   |
| Length extrapolation at 2×                | ≥95%   |
| Advantage over best matched-prior control | ≥5 pp  |
| Seed reliability                          | ≥95%   |

Keep these as long-term engineering targets alongside the existing frozen Rev14 preregistration. Don't retroactively change its gates.

The public benchmark figures are approximate leaderboard snapshots, not independently reproduced comparisons. The efficiency, fabric and higher-order targets are numbers I've proposed for our research program, not measured industry records.

**What I ultimately want us to build isn't simply a better LLM.** It's a computational substrate capable of matching frontier intelligence while learning continuously, organizing its own computation, retaining experience and performing meaningful internal deliberation at a fraction of the computational cost.

That's a much more interesting finish line.