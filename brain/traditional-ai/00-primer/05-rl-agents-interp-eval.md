# Primer 5: reinforcement learning, agents, interpretability, evaluation

The parts of mainstream AI outside the network itself.

## Reinforcement learning

- **TD learning, actor–critic, Q-learning, policy gradient (REINFORCE, PPO)** (Sutton & Barto 2018; Schulman et al. 2017) [K]. The TD error δ = r + γV(s′) − V(s) is the dopamine reward-prediction error (`../../affective/`, `../../01-neuroscience/08-basal-ganglia.md`).
- **Doya's (2002) map** [K] reads neuromodulators as RL hyperparameters: DA = δ, serotonin = γ (horizon), NE = β (exploration temperature), ACh = α (learning rate). In ML these are fixed by hand. In brain/ they are state-dependent controls.
- **Meta-RL** (Wang et al. 2018) [K]: a recurrent network trained across tasks learns a fast learning algorithm in its activations, a PFC model.
- **World models** (Dreamer, Hafner et al. 2020–2023; MuZero) [K]: learn a dynamics model and plan or train inside it. **JEPA** (LeCun 2022) [K]: predict in latent space, not pixels.
- **RL for LLMs**: RLHF (Ouyang et al. 2022), DPO, GRPO-style RL on verifiable rewards for reasoning models [K].

## Agents

An LLM agent is a loop: observe → think (chain of thought) → act (tool call) → observe. Relevant pieces:

- **Chain of thought / scratchpads** (Wei et al. 2022) [K]: intermediate tokens written to context and read back. External memory through the environment; inner speech as a control route (`../../psycholinguistics/`, PL9).
- **Self-consistency** (Wang et al. 2022) [K]: sample several reasoning paths and vote. Evidence accumulation across samples.
- **Tool use and retrieval**: re-sampling the world instead of holding (`../../embodied/`).
- **Agent memory systems**: primer 4.

## Interpretability

| Method | What it does | brain/ analogue |
|---|---|---|
| probing (linear classifiers on activations) | is c decodable? | H1 "decodable", MVPA decoding |
| control tasks (Hewitt & Liang 2019) [K] | is the probe or the representation doing the work? | Morgan's canon / lower-mechanism controls |
| **amnesic probing** (Elazar et al. 2021) [K] | remove c's direction and see if behaviour changes | the causal presence test: decodable ≠ used |
| ablation, activation patching, causal tracing (Meng et al. 2022; Heimersheim & Nanda 2024) [K] | lesion or swap activations and measure behaviour | lesion studies, double dissociations (`../../neuropsychology/`) |
| sparse autoencoders (Bricken et al. 2023; Templeton et al. 2024) [K] | decompose activations into interpretable features | single-unit tuning, but from superposition |
| logit lens / tuned lens [K] | read the prediction from intermediate layers | readout at each processing stage |
| circuits (Olsson et al. 2022; Wang et al. 2022 IOI) [K] | trace a mechanism head by head | connectomics + lesions |

## Evaluation and calibration

- **Calibration**: does stated confidence match accuracy? ECE, reliability diagrams. Kadavath et al. (2022) [K]: large LMs are fairly well calibrated on multiple choice and can predict whether they know an answer.
- **Metacognition with signal detection** (2025–2026) [V]: preprints apply meta-d′ and M-ratio to LLMs and argue calibration conflates what a model knows with how well it tracks what it knows; temperature shifts the confidence criterion without changing metacognitive sensitivity; verbalised-confidence scale format changes M-ratio. Evidence for real introspection is contested (Ackerman 2025) [V]. This is PSY-R (`../../psychophysics/ai/spec.md`) already being used on LLMs.
- **Long-context benchmarks**: needle-in-a-haystack, RULER, BABILong, LongMemEval [K/V].
- **Compositional generalisation**: SCAN (Lake & Baroni 2018), COGS (Kim & Linzen 2020); composition depth decay ("Faith and Fate", Dziri et al. 2023) [K].
- **Working-memory batteries for LLMs**: n-back and span tasks give mixed results; one 2025 study finds LLMs exceed human span norms but without the human link to other executive functions, "strong memory, weak control" (arXiv 2504.02789) [V]. That phrase is the storage ≠ presence point in one line.

## Why this matters for the translation

RL supplies the training route for gates (entry as an action). Interpretability supplies the lesion and probe toolkit. Calibration research supplies the monitor's readout. None of it needs to be invented; `brain/` mostly supplies the *questions* and the *controls* (null lesions, canon checks, causal rather than decodable criteria).
