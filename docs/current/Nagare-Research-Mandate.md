# Nagare: Independent Research and Discovery Mandate

*Adopted 2026-12-12. The agent works from this brief; the experimental history and proposed directions in the repo are evidence, not instructions for what must be discovered.*

## Primary objective

Develop Nagare toward a computational medium capable of acquiring, organizing, preserving, and reusing computation through experience.

We are not merely trying to build a better associative memory or achieve higher benchmark scores by increasing resources. We want to discover the mechanisms through which a shared adaptive medium can develop useful computational structure.

The existing results establish a starting point, not a prescribed solution.

## 1. Investigate the underlying limitations

Review the complete repository, including source code, mathematical derivations, raw experimental results, historical failures, and archived architectural approaches.

Determine:

- What fundamentally limits the current medium?
- Which limitations arise from representational capacity, accessibility, plasticity, optimization, or computational organization?
- Why can the architecture execute certain computations when supplied with appropriate parameters but fail to discover them through training?
- Which existing mechanisms are genuinely necessary, and which compensate for deficiencies elsewhere?
- What common mathematical principles explain both the successful and unsuccessful experiments?

Distinguish demonstrated limitations from assumptions and untested hypotheses.

## 2. Research existing solutions

Investigate relevant primary literature across machine learning, computational neuroscience, dynamical systems, adaptive control, numerical optimization, representation learning, and mathematics.

Identify established solutions, partially solved problems, and genuinely unresolved questions.

Do not restrict the investigation to architectures resembling Nagare. Look for transferable mathematical principles across disciplines.

Do not assume that biological inspiration implies computational superiority or that combining established mechanisms constitutes novelty.

## 3. Discover candidate solutions independently

Using the accumulated evidence, develop your own hypotheses for overcoming the identified limitations.

You are free to challenge the current architecture, mathematical formulation, experimental assumptions, and research direction.

Prefer mechanisms that explain multiple observations through a common principle rather than introducing independent patches for every failure.

For each promising hypothesis:

- Derive the mathematical mechanism.
- State its assumptions and expected limitations.
- Explain why it might resolve the observed problem.
- Identify competing explanations.
- Predict measurable outcomes before testing.
- Establish explicit falsification criteria.
- Estimate computational, memory, and learning costs.

Do not select a mechanism merely because it is elegant, biologically plausible, or consistent with previous expectations.

## 4. Required research outcomes

Investigate whether a shared computational medium can develop the following capabilities:

- **Reliable acquisition:** incorporate new information efficiently without unnecessary interference.
- **Computational discovery:** acquire useful transformations rather than merely store examples or select supplied transformations.
- **Functional equivalence:** representations that remain computationally interchangeable across histories and contexts.
- **Compositional reuse:** apply acquired computations to unfamiliar inputs and combine them in unseen ways.
- **Adaptive organization:** improve utilization of finite resources in response to changing demands.
- **Continual development:** preserve capabilities while acquiring new ones, recovering from perturbations.
- **Endogenous computation:** eventually perform useful internally driven computation without an external instruction per step.

These are desired properties, not instructions to implement separate modules for each capability.

## 5. Experimental methodology

Construct the smallest experiments capable of distinguishing competing hypotheses. Where possible:

- Isolate individual mechanisms before integration.
- Use analytical solutions and constructive witnesses to distinguish expressibility from learnability.
- Include conventional, simple, and strong alternative baselines.
- Compare under matched persistent state, effective parameters, computation, training exposure, and supervision; report unmatched dimensions explicitly.
- Use causal interventions to establish which internal structures perform the computation.
- Test generalization, preservation, transfer, and recovery rather than aggregate accuracy alone.
- Separate development from untouched confirmation experiments.
- Preserve negative results and raw measurements.

A successful benchmark is not sufficient evidence of emergent organization. Establish how the computation is acquired, where it resides, and whether the same structure supports multiple capabilities.

## 6. Avoid supplying the desired discovery

Diagnostic instruments, analytical controls, oracle constructions, and engineered references are permitted and encouraged. However, distinguish them from the candidate medium. Do not claim a capability has developed if its essential structure was supplied through predefined partitions, explicit operation identities, oracle routing or relevance labels, dedicated structures whose discovery is the subject, or evaluation-time access to hidden information.

## 7. Autonomous research loop

Work iteratively: examine evidence, identify the most consequential unresolved question, research prior work, form competing hypotheses, derive predictions, implement minimal controlled experiments, verify implementation and raw results, reject/revise/retain, update the math, select the next experiment. Do not stop at the first positive result; do not persist with a mechanism solely because of sunk cost.

## 8. Operational constraints

Preserve reproducibility and repository integrity. Record source revisions, seeds, configurations, budgets, backend, precision, and provenance. Manage compute responsibly; prefer analytical checks or smaller experiments over redundant training. Continue independently through reversible decisions. Escalate only when a decision changes project objectives, requires substantial resources, or cannot be resolved through available evidence.

## 9. Deliverables

Maintain the evolving research record (`Nagare-Research-Record.md`): current mathematical understanding, evidence-supported conclusions, rejected hypotheses with reasons, prior art and novelty assessment, candidate mechanisms and derivations, protocols and raw results, implementation verification, remaining uncertainties, and the next highest-value question. Keep the reference architecture separate from experimental candidates until advantages are demonstrated.

## Standard of success

The objective is not to validate Nagare's existing design but to discover what principles allow an adaptive medium to develop increasingly useful computational organization under finite resources. If the evidence indicates the current design is fundamentally unsuitable, demonstrate why and propose a better foundation. Follow the evidence rather than the architecture.
