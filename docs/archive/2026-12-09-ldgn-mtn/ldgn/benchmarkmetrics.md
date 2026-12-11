# **LDGN benchmark and evaluation framework**

We need a proper benchmark suite that extends beyond the TCC experiments. TCC establishes whether LDGN's internal machinery works, but eventually we need to establish whether it is competitive as an AI architecture.

Given LDGN 2.1's typed computational substrate, I would evaluate it against several different classes of systems, not just transformers. Neural program interpreters, recurrent networks, state-space models, memory-augmented networks, reinforcement learning systems and symbolic execution engines are all relevant competitors.

The overarching research questions should be:

- **Correctness:** Can LDGN reliably perform computations?
- **Learnability:** How much supervision, training data and compute does it require?
- **Composition:** Can it combine known operations into previously unseen computations?
- **Generalization:** Does it extrapolate beyond its training distribution?
- **Memory:** Can it retain, retrieve, modify and selectively forget information?
- **Efficiency:** Does its mathematical structure translate into actual computational savings?
- **Discovery:** Can it construct and reuse useful computational mechanisms?
- **Scalability:** Does it remain competitive as problems, state and model sizes increase?

I'll separate established external benchmarks from LDGN-specific mechanistic tests. Both are necessary, but they answer different questions.

## **1. The external benchmark catalogue**

I would organize the benchmark registry by capability, rather than by which architecture originally introduced the benchmark.

Priority definitions:

- **P0:** Foundational qualification, suitable for the current LDGN.
- **P1:** First external architecture comparisons.
- **P2:** Advanced capabilities requiring additional interfaces.
- **P3:** Long-term general-purpose AI evaluation.

### **A. Algorithmic reasoning and mathematical execution**

This is probably LDGN's most natural external research domain.

| Benchmark                 | Capability tested                   | Primary metric            | Priority |
| ------------------------- | ----------------------------------- | ------------------------- | -------- |
| CLRS-30                   | Execution of classical algorithms   | Official task score       | P1       |
| Binary addition           | Carry propagation                   | Exact sequence accuracy   | P0       |
| Multiplication            | Repeated structured computation     | Exact result accuracy     | P1       |
| Modular arithmetic        | Periodic and discrete computation   | Exact accuracy            | P0       |
| Parity/XOR                | Stateful Boolean accumulation       | Accuracy by length        | P0       |
| Dyck languages            | Nested structures and stack memory  | Recognition accuracy      | P1       |
| ListOps                   | Hierarchical expression evaluation  | Exact accuracy            | P1       |
| Sorting                   | Ordering and iterative manipulation | Exact sequence accuracy   | P1       |
| Graph reachability        | Multi-step relational reasoning     | Accuracy                  | P1       |
| Shortest path             | Planning and optimization           | Optimality gap            | P1       |
| Finite-state automata     | State transitions and recognition   | State/output accuracy     | P0       |
| Pushdown automata         | Recursive structure                 | Accuracy by nesting depth | P1       |
| Cellular automata         | Local rules and repeated evolution  | State prediction accuracy | P2       |
| Boolean circuit execution | Logical composition                 | Exact output accuracy     | P1       |
| Polynomial evaluation     | Numerical composition               | Relative numerical error  | P1       |

CLRS-30 is particularly valuable because it covers sorting, searching, dynamic programming, graph algorithms, string processing and geometric algorithms. Its canonical benchmark includes evaluation on larger problem sizes than those used during training.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

google-deepmind/clrs · GitHub+1



CLRS official implementation

I would initially select binary search, insertion sort, breadth-first search and longest common subsequence from CLRS. They exercise substantially different computational mechanisms without requiring the entire benchmark to be implemented immediately.

### **B. Memory and long-context processing**

This category should be a major focus because LDGN has an explicit mathematical memory substrate.

| Benchmark                             | Capability tested                     | Primary metric             | Priority |
| ------------------------------------- | ------------------------------------- | -------------------------- | -------- |
| Associative recall (AR)               | Retrieve a stored value               | Query accuracy             | P0       |
| Multi-query associative recall (MQAR) | Retrieve multiple associations        | Query accuracy             | P1       |
| Repeated-key recall                   | Retrieve the most recent value        | Exact accuracy             | P0       |
| Selective copying                     | Remember relevant tokens              | Sequence accuracy          | P0       |
| Induction heads task                  | Contextual pattern continuation       | Next-token accuracy        | P1       |
| Delayed recall                        | Retention over long delays            | Accuracy by delay          | P0       |
| Needle-in-a-haystack                  | Retrieval amid distractors            | Retrieval accuracy         | P1       |
| Multi-needle retrieval                | Retrieve several relevant facts       | Precision/recall           | P1       |
| RULER                                 | Multiple long-context capabilities    | Effective context length   | P2       |
| Long Range Arena                      | Long-sequence processing              | Task accuracy              | P2       |
| BABILong                              | Reasoning over dispersed facts        | Accuracy by context length | P2       |
| MAD                                   | Synthetic sequence-model capabilities | Task-specific scores       | P1       |
| Memory deletion                       | Remove selected information           | Deletion success           | P0       |
| Interference stress                   | Resist unrelated memory writes        | Accuracy degradation       | P0       |

**MQAR should be one of the first external benchmarks we implement.**

The Zoology research specifically investigates associative recall as a weakness of efficient attention-free language models. Its multi-query formulation is a stronger test than simple single-query associative recall.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.iclr.cc\&sz=32)

proceedings.iclr.cc



Zoology research paper · [Benchmark code](https://github.com/HazyResearch/zoology?utm_source=chatgpt.com)

For LDGN, we should measure both recall accuracy and how much memory was required to achieve it.

A model that achieves 100% recall by maintaining a complete key-value table has solved the task, but has not necessarily demonstrated efficient memory compression.

### **C. Compositional generalization**

These benchmarks directly address LDGN's central architectural hypothesis.

| Benchmark                 | Capability tested                       | Primary metric             | Priority |
| ------------------------- | --------------------------------------- | -------------------------- | -------- |
| SCAN                      | Novel combinations of instructions      | Exact sequence accuracy    | P1       |
| COGS                      | Novel linguistic structures             | Exact logical-form match   | P2       |
| CFQ                       | Novel semantic compositions             | Exact query match          | P2       |
| CLUTRR                    | Multi-hop relational inference          | Relation accuracy          | P2       |
| PCFG productivity         | Longer compositional expressions        | Exact sequence accuracy    | P1       |
| PCFG systematicity        | Unseen combinations of known operations | Exact accuracy             | P1       |
| RobustFill                | String transformation synthesis         | Program execution accuracy | P2       |
| Karel                     | Compositional program generation        | Execution success          | P2       |
| Held-out operator pairs   | Novel primitive combinations            | Exact accuracy             | P0       |
| Held-out operator triples | Deeper composition                      | Exact accuracy             | P0       |
| Instruction remapping     | Transfer to renamed instructions        | Adaptation efficiency      | P1       |

COGS explicitly tests systematic gaps in familiar linguistic structures, rather than only ordinary held-out examples. Research on SCAN and RobustFill also provides useful methods for separating length generalization from novel combinations of familiar subroutines.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://research.google\&sz=32)

research.google+1



The most important distinction for LDGN is between **executing a longer familiar computation** and **constructing a genuinely unfamiliar computation from familiar parts**.

Those must be separate metrics.

### **D. Reinforcement learning and credit assignment**

This category is especially relevant to E1c. We need to understand whether any failure originates in the architecture or the learning algorithm.

| Benchmark             | Capability tested                     | Primary metric         | Priority |
| --------------------- | ------------------------------------- | ---------------------- | -------- |
| BSuite                | Fundamental RL capabilities           | Normalized task scores | P1       |
| POPGym                | Memory under partial observability    | Episode return         | P1       |
| T-maze                | Remember earlier observations         | Success rate by delay  | P0       |
| Key-to-Door           | Delayed causal credit                 | Success rate           | P1       |
| Umbrella Length       | Long-horizon credit assignment        | Return by horizon      | P1       |
| Delayed Catch         | Delayed reward learning               | Episode return         | P1       |
| MiniGrid Memory       | Stateful navigation                   | Success rate           | P1       |
| BabyAI                | Instruction-conditioned behavior      | Success rate           | P2       |
| Procgen               | Generalization to unseen environments | Normalized return      | P2       |
| MiniHack              | Sequential reasoning and exploration  | Success rate           | P2       |
| Contextual bandits    | Adaptive action selection             | Cumulative regret      | P0       |
| Nonstationary bandits | Adaptation to changing rules          | Dynamic regret         | P1       |
| Sparse-reward chains  | Discover critical action sequences    | Samples to success     | P0       |

Research on credit assignment identifies several useful controlled environments, including Key-to-Door, Umbrella Length and delayed Catch. These help separate the need to remember information from the need to assign delayed rewards to earlier decisions.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc\&sz=32)

proceedings.neurips.cc



Procgen provides sixteen procedurally generated environments for testing generalization and sample efficiency, although it would require a substantially more developed observation and action interface than LDGN currently has.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://openai.com\&sz=32)

OpenAI



Procgen repository

### **E. Program synthesis and computational discovery**

This is the longer-term destination of LDGN's learned instruction machine.

| Benchmark               | Capability tested                            | Primary metric                  | Priority |
| ----------------------- | -------------------------------------------- | ------------------------------- | -------- |
| DeepCoder-style tasks   | Program synthesis from examples              | Functional correctness          | P2       |
| RobustFill              | String transformation programs               | Held-out example accuracy       | P2       |
| Karel                   | Structured program generation                | Execution success               | P2       |
| DreamCoder domains      | Reusable abstraction discovery               | Solve rate and search cost      | P2       |
| SyGuS                   | Constraint-based program synthesis           | Valid solutions                 | P2       |
| ARC-AGI-1               | Abstract rule induction                      | Exact task success              | P3       |
| ARC-AGI-2               | More challenging abstract composition        | Exact task success              | P3       |
| Symbolic regression     | Discover mathematical expressions            | Error and expression complexity | P2       |
| Feynman equations       | Recover mathematical relationships           | Symbolic/numerical correctness  | P2       |
| Primitive consolidation | Discover reusable subroutines                | Verified reuse rate             | P1       |
| Algorithm compression   | Reduce computation while preserving behavior | Verified cost reduction         | P2       |

DreamCoder is particularly relevant to our eventual direction. It learns a reusable library of program components alongside a neural search policy. Its research objectives overlap with the proposed LDGN mechanism-consolidation lifecycle.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

doi.org



I would consider DreamCoder a genuine research comparator, not merely an interesting reference.

ARC-AGI is also relevant, but we shouldn't rush into it. The benchmark requires abstraction from examples and exact output construction. Official evaluation rules explicitly guard against tuning on held-out tasks.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arcprize.org\&sz=32)

arcprize.org+1



ARC evaluation guide

### **F. General language and AI capabilities**

Once LDGN supports a genuine language-model interface, these become relevant.

| Benchmark               | Capability                         | Metric                            |
| ----------------------- | ---------------------------------- | --------------------------------- |
| WikiText-103            | Language modeling                  | Perplexity                        |
| TinyStories             | Small-model language learning      | Perplexity and generation quality |
| FineWeb held-out corpus | Language modeling at scale         | Loss/perplexity                   |
| LAMBADA                 | Contextual word prediction         | Accuracy                          |
| HellaSwag               | Commonsense completion             | Accuracy                          |
| PIQA                    | Physical commonsense               | Accuracy                          |
| WinoGrande              | Contextual reference resolution    | Accuracy                          |
| ARC-Easy/Challenge      | Science questions                  | Accuracy                          |
| MMLU                    | Broad knowledge                    | Macro accuracy                    |
| MMLU-Pro                | More demanding knowledge reasoning | Accuracy                          |
| GSM8K                   | Mathematical word problems         | Exact answer accuracy             |
| MATH-500                | Mathematical reasoning             | Exact answer accuracy             |
| GPQA                    | Advanced scientific reasoning      | Accuracy                          |
| HumanEval               | Code generation                    | Pass\@k                           |
| MBPP                    | Basic programming tasks            | Pass\@k                           |
| LiveCodeBench           | Programming generalization         | Pass\@k                           |
| LongBench               | Long-context language tasks        | Task-specific score               |
| RULER                   | Effective context capabilities     | Score by length                   |

These are P3 benchmarks, not current release requirements.

We must first develop a suitable tokenization, vocabulary, input representation and output interface. Testing the current five-token-category instruction machine on MMLU would tell us essentially nothing useful.

For long-context evaluation, RULER is particularly useful because it varies both sequence length and task complexity across multiple task categories.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



Official RULER repository

## **2. Which architectures should LDGN compete against?**

We should establish a permanent baseline registry. Not every baseline needs to run against every benchmark, but every architectural claim needs an appropriate competitor.

| Architecture                   | Why compare against it?                 | Priority |
| ------------------------------ | --------------------------------------- | -------- |
| Exact integer counter          | Temporal computation ceiling            | P0       |
| Exact key-value store          | Memory correctness ceiling              | P0       |
| Authored symbolic interpreter  | Execution correctness and cost          | P0       |
| Token-only LDGN                | Static versus adaptive computation      | P0       |
| Integer/KV LDGN                | Value of harmonic mathematics           | P0       |
| GRU                            | Standard recurrent learning             | P0       |
| LSTM                           | Gated persistent memory                 | P0       |
| Transformer                    | General attention-based computation     | P1       |
| Linear Transformer             | Efficient attention                     | P1       |
| Mamba                          | Selective state-space computation       | P1       |
| Mamba-2                        | Structured state-space computation      | P1       |
| Gated DeltaNet                 | Selective associative memory updates    | P1       |
| RWKV                           | Efficient recurrent language modeling   | P1       |
| Hyena                          | Long-sequence convolutional computation | P1       |
| Gated Linear Attention         | Input-dependent recurrent attention     | P1       |
| Vector Symbolic Architecture   | Algebraic binding and superposition     | P1       |
| Neural Turing Machine          | Learned memory addressing               | P2       |
| Differentiable Neural Computer | Learned external memory management      | P2       |
| Neural Programmer-Interpreter  | Learned instruction execution           | P2       |
| Neural Module Networks         | Learned modular composition             | P2       |
| Neural GPU                     | Learned algorithmic execution           | P2       |
| Graph Neural Network           | Relational computation                  | P2       |
| Neural Algorithmic Reasoner    | Structured algorithm execution          | P2       |
| DreamCoder                     | Computational abstraction discovery     | P2       |
| Enumerative program synthesis  | Discrete composition search             | P2       |
| Mixture of Experts             | Conditional computational allocation    | P2       |
| Adaptive Computation Time      | Variable execution depth                | P2       |

### **Particularly important competitors**

**Transformer**

Tests whether explicit mathematical state offers advantages over flexible attention-based information retrieval.

**Mamba and Mamba-2**

Tests whether typed mathematical execution offers advantages over efficient continuous state evolution.

**Gated DeltaNet and vector symbolic memory**

Tests whether LDGN's binding, cleanup and overwrite mechanisms are competitive associative memory implementations.

**Neural Programmer-Interpreter and DreamCoder**

Tests whether LDGN's instruction selection and eventual primitive discovery offer anything beyond existing neural program execution and synthesis approaches.

The MAD laboratory is particularly useful here. It already provides a collection of architectural primitives and standardized synthetic evaluation tasks. We should reuse its infrastructure where possible instead of implementing every competitor ourselves.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



## **3. LDGN's internal mechanistic benchmark suite**

External benchmarks tell us how well LDGN performs. Internal benchmarks tell us **why**.

I would establish the following permanent test families.

| ID  | Benchmark family             | What it measures                            |
| --- | ---------------------------- | ------------------------------------------- |
| M01 | Temporal counting            | Exact event accumulation                    |
| M02 | Modular tracking             | Periodic state correctness                  |
| M03 | Relative phase               | Relationships between clocks                |
| M04 | Dynamic periods              | Adaptation to new temporal rules            |
| M05 | Associative binding          | Key-value storage                           |
| M06 | Memory overwrite             | Replacement correctness                     |
| M07 | Memory deletion              | Selective forgetting                        |
| M08 | Memory interference          | Capacity under superposition                |
| M09 | Conditional writes           | State-dependent decisions                   |
| M10 | Conditional retrieval        | Context-dependent read operations           |
| M11 | Temporal-content composition | Interaction between computational families  |
| M12 | Nested composition           | Multi-stage operation sequences             |
| M13 | Concurrent timers            | Multiple active computational processes     |
| M14 | Dynamic routing              | Selection among memory slots                |
| M15 | Variable computation         | Adaptive microstep allocation               |
| M16 | Transaction integrity        | Atomicity and rollback                      |
| M17 | Numerical stability          | Long-horizon mathematical correctness       |
| M18 | Counterfactual control       | Causal dependence on internal state         |
| M19 | Delayed credit               | Learning from final outcomes                |
| M20 | Primitive discovery          | Construction of useful subroutines          |
| M21 | Primitive reuse              | Transfer of discovered mechanisms           |
| M22 | Computational compression    | Equivalent but cheaper computation          |
| M23 | Continual learning           | Acquisition without forgetting              |
| M24 | Novelty and relevance        | Surprise-guided computation                 |
| M25 | Structural transfer          | Generalization to unseen task families      |
| M26 | Fault recovery               | Recovery from corrupted state               |
| M27 | Resource allocation          | Accuracy under constrained compute          |
| M28 | Representation invariance    | Robustness to equivalent coordinate systems |

These are proposed LDGN-specific benchmark families, not existing published standardized benchmarks.

### **The benchmark difficulty matrix**

Each family should expose independently configurable difficulty dimensions.

### **LDGN benchmark configuration explorer**

Illustrative test configuration, not an executed benchmark.Sequence length

6425610244096

Active memory keys

41664256

Composition depth

13612

Distractor tokens

50%

Delayed reward horizon

32 tokens

Microstep budget

24816

{\
&#x20; "sequence_length": 256,\
&#x20; "active_keys": 16,\
&#x20; "composition_depth": 3,\
&#x20; "distractor_fraction": 0.5,\
&#x20; "reward_delay": 32,\
&#x20; "microstep_budget": 8\
}

&#x20;Copy test configuration

We should sweep individual dimensions first, then test their interactions. A full Cartesian product would quickly become computationally impractical.

## **4. Master metrics registry**

This is arguably more important than the benchmark list itself.

Every experiment should produce standardized measurements that can be compared across architectures, tasks and versions.

### **A. Correctness metrics**

| Metric                       | Definition                                   | Direction |
| ---------------------------- | -------------------------------------------- | --------- |
| Exact-match accuracy         | Completely correct outputs / examples        | ↑         |
| Balanced accuracy            | Mean recall across specified classes         | ↑         |
| Token accuracy               | Correct output tokens / total tokens         | ↑         |
| Sequence accuracy            | Entirely correct sequences / total sequences | ↑         |
| Precision                    | TP / (TP + FP)                               | ↑         |
| Recall                       | TP / (TP + FN)                               | ↑         |
| F1                           | Harmonic mean of precision and recall        | ↑         |
| Cross-entropy                | Negative log-likelihood                      | ↓         |
| Perplexity                   | Exponential of mean token cross-entropy      | ↓         |
| Numerical absolute error     | Distance from reference output               | ↓         |
| Numerical relative error     | Error relative to reference magnitude        | ↓         |
| Optimality gap               | Distance from optimal solution cost          | ↓         |
| Oracle agreement             | Fraction matching exact reference            | ↑         |
| Counterfactual pair accuracy | Both members answered correctly              | ↑         |
| Worst-group accuracy         | Lowest predefined subgroup score             | ↑         |

For LDGN, exact-match accuracy and counterfactual pair accuracy should generally be preferred over partial credit when evaluating mathematical execution.

### **B. Learning metrics**

| Metric                       | What it measures                        |
| ---------------------------- | --------------------------------------- |
| Samples to 90%               | Sample efficiency                       |
| Samples to 95%               | Qualification efficiency                |
| Updates to threshold         | Optimization efficiency                 |
| Training time to threshold   | Practical learnability                  |
| Training FLOPs to threshold  | Compute efficiency                      |
| Training joules to threshold | Energy efficiency                       |
| Learning-curve AUC           | Performance throughout training         |
| Seed success rate            | Probability of successful training      |
| Gradient norm                | Optimization stability                  |
| Gradient variance            | Credit-assignment difficulty            |
| Policy entropy               | Exploration and decision uncertainty    |
| Critic prediction error      | Quality of reward baseline              |
| Advantage variance           | Policy-gradient signal stability        |
| Rare instruction accuracy    | Learning of infrequent critical actions |
| Supervision dependence       | Trace-supervised versus answer-only gap |
| Hyperparameter sensitivity   | Robustness to training configuration    |

Thresholds that are never reached should be reported as not reached within budget, not silently omitted.

### **C. Generalization metrics**

| Metric                         | What it measures                                    |
| ------------------------------ | --------------------------------------------------- |
| In-distribution accuracy       | Familiar task performance                           |
| OOD accuracy                   | Unfamiliar distributions                            |
| Generalization gap             | ID score minus OOD score                            |
| Length extrapolation           | Performance beyond training lengths                 |
| Vocabulary extrapolation       | Transfer to new symbols                             |
| Cardinality extrapolation      | Transfer to more objects or keys                    |
| Composition extrapolation      | Transfer to deeper computations                     |
| Systematic generalization      | Unseen combinations of familiar parts               |
| Rule transfer                  | Adaptation to new computational rules               |
| Zero-shot transfer             | Performance without additional training             |
| Few-shot adaptation            | Performance after limited examples                  |
| Effective context length       | Maximum length maintaining a quality threshold      |
| Effective composition depth    | Maximum depth maintaining a quality threshold       |
| Effective memory capacity      | Maximum stored associations maintaining a threshold |
| Distribution-shift degradation | Sensitivity to changed input distributions          |

For length extrapolation, I would standardize the ratio:

\\[ r_L=\frac{L\_{\mathrm{test}}}{L\_{\mathrm{train,max}}} \\]

Test at 1×, 2×, 4×, 8×, 16× and eventually 64×.

This makes generalization comparisons more meaningful than simply saying a model worked at sequence length 512.

### **D. Execution and architectural metrics**

These are particularly important for LDGN and are less common in conventional neural network evaluations.

| Metric                         | What it measures                          |
| ------------------------------ | ----------------------------------------- |
| Microsteps per token           | Internal execution cost                   |
| Microsteps per correct answer  | Useful computational cost                 |
| Microstep budget failure rate  | Insufficient or misallocated computation  |
| Invalid instruction rate       | Contract violations                       |
| Premature termination rate     | Incorrect STOP/EMIT behavior              |
| Transaction rollback rate      | Failed execution                          |
| Instruction utilization        | Frequency of each operator                |
| Instruction coverage           | Fraction of catalog used                  |
| Instruction redundancy         | Executed operations with no causal effect |
| First incorrect instruction    | Earliest source of execution failure      |
| Oracle trace agreement         | Similarity to reference execution         |
| Causal instruction importance  | Effect of instruction interventions       |
| Candidate mask density         | Fraction of instructions available        |
| Routing sparsity               | Fraction of slots or operators activated  |
| Useful write ratio             | Writes contributing to task success       |
| Missed write rate              | Required writes not performed             |
| False write rate               | Unnecessary or incorrect writes           |
| State mutation frequency       | How often persistent state changes        |
| Deterministic replay agreement | Reproducibility of execution              |
| Invariant violation rate       | Mathematical contract failures            |

Trace agreement should remain a diagnostic. A different instruction sequence that computes the correct result is not necessarily wrong.

### **E. Memory metrics**

| Metric                                   | What it measures                                                 |
| ---------------------------------------- | ---------------------------------------------------------------- |
| Persistent state bytes                   | Actual memory footprint                                          |
| Temporary workspace bytes                | Execution overhead                                               |
| Codebook bytes                           | Representation storage                                           |
| Ledger bytes                             | Exact overwrite bookkeeping                                      |
| Bytes per stored association             | Storage efficiency                                               |
| Bytes per correctly recalled association | Useful storage efficiency                                        |
| Recall accuracy by capacity              | Memory scaling                                                   |
| Recall accuracy by delay                 | Retention                                                        |
| Cross-talk RMS                           | Algebraic interference                                           |
| Cleanup margin                           | Separation between candidate values                              |
| Overwrite precision                      | Correct replacement                                              |
| Stale retrieval rate                     | Old values incorrectly retained                                  |
| Deletion success                         | Correct selective removal                                        |
| Catastrophic interference                | Unrelated associations destroyed                                 |
| Memory saturation point                  | Capacity at specified quality                                    |
| Read/write latency                       | Access cost                                                      |
| Retention half-life                      | Delay until recall falls to half its reference level, if reached |

For LDGN, the memory cost must include all supporting structures:

\\[ B\_{\mathrm{total}}= B\_{\mathrm{state}}+ B\_{\mathrm{codebook}}+ B\_{\mathrm{ledger}}+ B\_{\mathrm{workspace}} \\]

No hiding a conventional database behind a tiny harmonic vector and calling the whole thing compressed memory.

### **F. Computational performance metrics**

| Metric                         | Unit              |
| ------------------------------ | ----------------- |
| Trainable parameters           | Count             |
| Frozen parameters/constants    | Count and bytes   |
| Active parameters per step     | Count             |
| Training FLOPs                 | FLOPs             |
| Inference FLOPs                | FLOPs             |
| Integer/Boolean operations     | Operations        |
| External tokens processed      | Tokens/s          |
| Internal instructions executed | Instructions/s    |
| Completed episodes             | Episodes/s        |
| Correct answers                | Correct answers/s |
| Single-example latency         | ms                |
| Median latency                 | p50 ms            |
| Tail latency                   | p95/p99 ms        |
| Peak training memory           | MiB/GiB           |
| Peak inference memory          | MiB/GiB           |
| GPU utilization                | %                 |
| CPU utilization                | %                 |
| Memory bandwidth               | GB/s              |
| Kernel launch count            | Count             |
| Energy consumption             | Joules            |
| Energy per correct answer      | Joules            |
| Compilation overhead           | Seconds           |
| Initialization overhead        | Seconds           |
| Model checkpoint size          | Bytes             |

MLPerf is a good methodological reference for measuring inference performance at controlled quality targets and under different load scenarios. We should adopt similar discipline without claiming that our custom LDGN tests are official MLPerf results.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://mlcommons.org\&sz=32)

MLCommons V6.1+1



MLPerf benchmark rules

### **G. Reliability and robustness metrics**

| Metric                     | What it measures                 |
| -------------------------- | -------------------------------- |
| Mean across seeds          | Expected observed performance    |
| Median across seeds        | Typical performance              |
| Worst seed                 | Observed downside                |
| Standard deviation         | Run variability                  |
| Interquartile mean         | Robust aggregate performance     |
| 95% confidence interval    | Estimation uncertainty           |
| Probability of improvement | Comparative reliability          |
| Training failure rate      | Optimization failures            |
| NaN/Inf rate               | Numerical instability            |
| Precision sensitivity      | FP64/FP32/BF16/FP16 behavior     |
| State corruption tolerance | Robustness to perturbed state    |
| Input noise tolerance      | Robustness to distractors        |
| Recovery time              | Steps to recover from disruption |
| Calibration error          | Accuracy of predicted confidence |
| Brier score                | Probabilistic prediction quality |
| Reproducibility rate       | Agreement across repeated runs   |

The rliable research is especially useful for our experiments because it recommends uncertainty intervals, performance profiles and robust aggregate statistics instead of relying on single mean scores.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://psc-g.github.io\&sz=32)

psc-g.github.io+1



### **H. Computational discovery metrics**

This is the category I would eventually want LDGN to distinguish itself in.

| Metric                       | What it measures                                 |
| ---------------------------- | ------------------------------------------------ |
| Novel valid compositions     | Newly constructed computational sequences        |
| Verified composition rate    | Fraction passing semantic verification           |
| Functional equivalence rate  | Agreement with reference behavior                |
| Primitive reuse frequency    | Use of discovered subroutines                    |
| Cross-task primitive reuse   | Transfer between task families                   |
| Program compression ratio    | Original versus consolidated representation size |
| Execution compression ratio  | Original versus consolidated execution cost      |
| Discovery compute            | Resources spent finding mechanisms               |
| Discovery sample efficiency  | Examples required for discovery                  |
| Library growth               | Number and size of retained primitives           |
| Library redundancy           | Equivalent or unused primitives                  |
| Abstraction depth            | Composition hierarchy                            |
| Consolidation break-even     | Reuses needed to recover discovery cost          |
| Human-authored structure     | Amount of supplied computational knowledge       |
| Autonomous discovery success | Valid mechanisms found without traces            |

A novel composition should not count as a discovery simply because its instruction sequence differs. It must demonstrate functional usefulness, and equivalence or novelty claims must be supported by verification appropriate to the domain.

## **5. Derived efficiency metrics worth standardizing**

Instead of inventing one universal intelligence score, I would derive a handful of interpretable measurements.

### **Useful computational throughput**

\\[ T\_{\mathrm{useful}}= \frac{N\_{\mathrm{correct}}}{t\_{\mathrm{wall}}} \\]

This penalizes systems that run quickly but produce incorrect results.

### **Learning efficiency**

\\[ E\_{\mathrm{learn}}= \frac{1}{C\_{\mathrm{train}}(A\geq\tau)} \\]

Where \\(C\_{\mathrm{train}}\\) is the training compute needed to reach a fixed quality threshold.

### **Effective memory efficiency**

\\[ E\_{\mathrm{mem}}(\tau)= \frac{N\_{\max}(A\geq\tau)} {B\_{\mathrm{total}}} \\]

This measures how many associations can be reliably stored per byte.

### **Composition efficiency**

\\[ E\_{\mathrm{comp}}= \frac{N\_{\mathrm{correct}}} {\sum_i b_i} \\]

Where \\(b_i\\) is the number of internal microsteps executed for example \\(i\\).

This is most meaningful for comparisons within LDGN or between systems with comparable instruction costs. Across fundamentally different architectures, use measured runtime or energy instead.

### **Supervision dependence**

\\[ G\_{\mathrm{sup}}= A\_{\mathrm{trace}}-A\_{\mathrm{answer}} \\]

This is particularly important right now. A large gap would indicate that the current learning procedure depends heavily on privileged instruction traces.

### **Consolidation break-even**

\\[ N\_{\mathrm{break-even}}= \left\lceil \frac{C\_{\mathrm{discovery}}+C\_{\mathrm{verification}}} {C\_{\mathrm{original}}-C\_{\mathrm{consolidated}}} \right\rceil \\]

This applies when the consolidated operation is cheaper and all costs use comparable units.

It tells us how many times a discovered primitive must be reused before discovering it was economically worthwhile.

## **6. Never compare architectures using only one resource budget**

A model can win at matched parameter count and lose at matched compute. It can win at matched compute and lose at matched persistent memory.

We need several independent comparison regimes.

**Iso-parameter**

Same trainable parameter budget

**Iso-state**

Same persistent inference memory

**Iso-compute**

Same training or inference compute

**Iso-data**

Same training examples and supervision

**Iso-time**

Same measured wall-clock budget

**Iso-quality**

Same output accuracy threshold

**Iso-energy**

Same measured energy budget

MAD explicitly addresses both state and parameter normalization, making it particularly relevant to comparing LDGN against conventional sequence architectures.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



### **Use Pareto frontiers**

Rather than forcing all models into one ranking, plot their accuracy against their resource requirements.

### **Example accuracy-cost frontier**

Illustrative data only. Green configurations are not dominated by another configuration with lower cost and higher accuracy.

The goal is for LDGN to move the frontier, not merely win at an arbitrarily selected model size.

## **7. The three most useful external research frameworks**

If we only integrate three existing frameworks initially, I would choose these.

## **1. MAD**

Mechanistic Architecture Design

Small-scale sequence tasks designed to investigate architecture capabilities before expensive language-model training. The published research investigates relationships between synthetic performance and scaling behavior.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

proceedings.mlr.press



Best overall architecture-development framework

[Implementation](https://github.com/athms/mad-lab/blob/main/README.md?utm_source=chatgpt.com)[Paper](https://proceedings.mlr.press/v235/poli24a.html?utm_source=chatgpt.com)[Dataset](https://zenodo.org/records/10843663?utm_source=chatgpt.com)

## **2. CLRS-30**

Algorithmic reasoning

A standardized suite of classical algorithm tasks with structured inputs and out-of-distribution problem sizes.

Best mathematical computation benchmark

[Implementation](https://github.com/google-deepmind/clrs?utm_source=chatgpt.com)[Paper](https://proceedings.mlr.press/v162/velickovic22a?utm_source=chatgpt.com)

## **3. POPGym**

Partially observable reinforcement learning

Fifteen environments and thirteen memory-model baselines in its published benchmark, making it useful for controlled memory and sequential decision-making experiments.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



Best initial RL and memory-control framework

[Implementation](https://github.com/proroklab/popgym?utm_source=chatgpt.com)[Paper](https://arxiv.org/abs/2303.01859?utm_source=chatgpt.com)

MQAR should also be integrated as a standalone external memory test.

Eventually, the EleutherAI Language Model Evaluation Harness can provide standardized language evaluation without requiring us to maintain implementations of every NLP benchmark.

## **8. Proposed LDGN benchmark levels**

I would make the benchmark suite independent of LDGN's architectural version numbers.

Call it **LDGN-Bench**, with its own versioning and frozen task definitions.

B0

Mathematical integrity

Current

Operator equivalence, numerical contracts, transaction integrity.

B1

Primitive capabilities

Current

Counting, recall, overwrite, retention and conditional operations.

B2

Learned orchestration

In progress

TCC-4, counterfactual decisions, answer-only learning.

B3

External sequence benchmarks

Next

MAD, MQAR, parity, copying and formal languages.

B4

Algorithmic reasoning

Planned

CLRS, SCAN, recursive and relational computation.

B5

Adaptive decision-making

Planned

POPGym, BSuite and delayed credit assignment.

B6

Computational discovery

Research

Program synthesis, primitive consolidation and transfer.

B7

General language modeling

Future

Perplexity, commonsense, knowledge, math and coding.

B8

General-purpose adaptation

Future

Abstract reasoning, continual learning and unfamiliar tasks.

The levels indicate research scope, not a numerical intelligence ranking.

## **9. Standard experimental reporting protocol**

Every benchmark run should save the same metadata and measurement schema.

```
benchmarks/
├── registry.yaml
├── protocols/
│   ├── correctness.yaml
│   ├── generalization.yaml
│   ├── learning.yaml
│   └── performance.yaml
├── tasks/
│   ├── internal/
│   ├── mad/
│   ├── mqar/
│   ├── clrs/
│   ├── scan/
│   └── popgym/
├── baselines/
├── adapters/
├── metrics/
│   ├── correctness.py
│   ├── learning.py
│   ├── execution.py
│   ├── memory.py
│   ├── efficiency.py
│   └── statistics.py
├── manifests/
├── results/
├── reports/
└── tests/
```

### **Mandatory run manifest**

```
benchmark_version: "1.0"
architecture_version: "2.1"
task_id: "TCC-4"
task_version: "1.0"

model:
  name: "LDGN"
  trainable_parameters: null
  frozen_parameters: null
  persistent_state_bytes: null
  instruction_catalog_hash: null

training:
  supervision: "answer_only"
  seed: null
  updates: 2000
  training_examples: null
  training_tokens: null
  optimizer: null
  wall_seconds: null
  compute_flops: null

evaluation:
  split: "confirmation"
  sequence_lengths: [64, 128, 256, 512]
  examples_per_stratum: 1024
  dataset_hash: null

metrics:
  balanced_accuracy: null
  exact_accuracy: null
  counterfactual_accuracy: null
  write_precision: null
  write_recall: null
  budget_failure_rate: null
  microsteps_per_token: null
  correct_answers_per_second: null
  peak_memory_bytes: null
  energy_joules: null

environment:
  git_commit: null
  config_hash: null
  hardware: null
  framework_version: null
  dtype: null
```

This is an illustrative manifest consistent with the current experiment. The actual frozen configuration should take precedence.

### **Statistical requirements**

Use five development seeds and twenty fresh confirmation seeds as our current default, with additional runs justified by observed variability.

For comparative claims, report paired differences on shared evaluation data, seed-level uncertainty, worst-seed results and subgroup performance. Correct for multiple comparisons within preregistered hypothesis families.

Never treat thousands of examples evaluated by one trained model as thousands of independent training runs.

Also preserve failed runs. Training failures are architectural evidence, not inconvenient data.

## **10. The first benchmark suite I would actually run**

We now have a comprehensive registry, but I don't want to repeat our earlier mistake of launching too many experiments simultaneously.

After the current E1b and E1c experiments, this would be my proposed first external benchmark battery.

### **Initial benchmark battery**

5/10 selected

**TCC-4 answer-only**

Autonomous instruction composition

**MQAR**

Competitive associative memory

**MAD selective copying**

Selective information retention

**MAD in-context recall**

Context-dependent retrieval

**Parity and modular tracking**

Temporal and discrete computation

**Dyck recognition**

Nested computational structure

**SCAN**

Systematic composition

**CLRS binary search**

Iterative algorithmic reasoning

**CLRS insertion sort**

State manipulation

**POPGym Count Recall**

Memory-dependent decision-making

&#x20;Copy selected benchmarks

For the first external comparison, use LDGN, GRU, LSTM, Transformer, Mamba-2 and Gated DeltaNet where supported, plus exact task-specific reference algorithms.

Not all of these models can currently consume the same interface. The benchmark adapters must be qualified before comparing scores.

## **11. What would constitute a major LDGN breakthrough?**

I would define separate achievements rather than declaring success based on a single benchmark.

| Achievement              | Evidence required                                           |
| ------------------------ | ----------------------------------------------------------- |
| Mathematical correctness | Oracle agreement and contract qualification                 |
| Learned execution        | Reliable trace-supervised state-dependent behavior          |
| Autonomous composition   | Answer-only learning on held-out episodes                   |
| Competitive architecture | Matches strong neural baselines under controlled budgets    |
| Superior memory          | More reliable associations at matched memory cost           |
| Superior generalization  | Better OOD length or composition performance                |
| Superior learning        | Fewer samples or less compute to reach matched quality      |
| Superior efficiency      | Better measured runtime or energy at matched quality        |
| Computational discovery  | Useful verified compositions without authored traces        |
| Reusable intelligence    | Discovered mechanisms improve unfamiliar tasks              |
| Scalable architecture    | Advantages persist across multiple model and compute scales |

Our current 99.61% TCC-4 development result belongs to **learned execution**, not yet autonomous composition.&#x20;

RESULTS_v2.1.md



## **12. Research priorities**

### **Recommended evaluation priority**

My proposed allocation of initial benchmark-development effort, not empirical results.

Autonomous composition

30%

Memory and retention

25%

Algorithmic reasoning

20%

Computational efficiency

15%

Robustness and reliability

10%

The biggest research opportunity is not necessarily making LDGN outperform transformers at everything. It's identifying the computational regimes where LDGN's combination of exact mathematical operations, persistent typed state and learned orchestration provides a measurable advantage.

**MAD + MQAR + CLRS + POPGym + our internal TCC suite** would give us a remarkably strong foundation for investigating that.

The research above combines published benchmark frameworks with proposed LDGN-specific tests and metrics. I have verified the principal external frameworks through web research, but haven't independently audited every listed dataset implementation, established current leaderboard scores or run any of the comparisons. The priorities, resource allocations and proposed internal metrics are design recommendations.

I would make this a separate, permanent **LDGN-Bench v1.0** specification rather than embedding the entire benchmark catalogue into the architecture document. That way, every future LDGN architecture can be evaluated against the same scientific measuring instrument.