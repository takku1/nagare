# Nagare novelty and runtime operator acquisition: findings

Date: 2026-12-11. Exploratory audit and completed standalone mechanism experiment.

## Finding

The proposed direction is worth testing, but the current success criteria are too permissive to establish emergent computational organization. A deliberately engineered sparse fast-weight system acquired two operations, generalized to unseen inputs, composed them and transferred one while preserving the other. Ordinary explicitly separated affine regression did the same with far less state. Therefore these behavioral signatures, without controls for supplied representations and intervention knowledge, cannot distinguish Nagare's stronger hypothesis.

This experiment neither validates nor refutes Nagare itself. It does not run `rdm/core.py`, train a new Nagare checkpoint, reproduce N5k, or implement faithful SRWM/Hope/MesaNet baselines. It supplies a concrete counterexample to an inference the proposed research program must avoid.

## Deliverables and provenance

- [Pre-run specification](Nagare-DFA-Spec.md).
- [Standalone executable](../../nagare/standalone/dfa_audit/run.py).
- [Per-episode results](../../nagare/standalone/dfa_audit/results/episodes.jsonl): 2,500 rows, five arms × 500 episodes.
- [Summary and provenance](../../nagare/standalone/dfa_audit/results/summary.json): all seed means, SDs, gates, dependency versions, hashes and run duration.

Repository HEAD inspected: `915d12b13041f1d022e0516e9565b7088d034530`. The experiment files were uncommitted additions; script SHA256 is the exact experiment identifier:

`bb37ec0521f8ab5bdf799e6bb6674cc564682cb75f94ee6f946451939c8ef384`

Spec SHA256 at execution:

`0c5509c19991bc661bae83a0752e0546a0f1fd0ba427ccd4b19b590608fcbc0a`

Python 3.12.10, NumPy 2.2.6; 12.53 seconds for the full experiment on this machine. Runtime is descriptive, not an architecture performance comparison. The precise Python version is recorded in summary JSON and should take precedence if this prose differs.

Reproduce from `Z:\ldgn`:

```powershell
py nagare/standalone/dfa_audit/run.py --output nagare/standalone/dfa_audit/reproduction
```

Default seeds 3100–3104, 100 episodes per seed, 32 query vectors per episode. These are independent development seeds, not Nagare confirmation seeds. No existing production architecture, checkpoint or benchmark result was changed.

## What the literature supports

The supplied audit's central warning is supported: Nagare sits in an existing research family. [Fast-weight programmers](https://proceedings.mlr.press/v139/schlag21a.html), [recurrent fast-weight memory](https://proceedings.neurips.cc/paper_files/paper/2016/hash/9f44e956e3a2b7b5598c625fcc802c36-Abstract.html), [SORN](https://pmc.ncbi.nlm.nih.gov/articles/PMC2773171/), [self-referential weight matrices](https://proceedings.mlr.press/v162/irie22b.html), and [differentiable plasticity](https://proceedings.mlr.press/v80/miconi18a.html) establish substantial mechanism and organizational precedent.

[MesaNet's publisher record](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2c3d5a4eff20d24390a445762d61bfbb-Abstract-Conference.html) confirms the online-optimization comparison. [Google's Nested Learning summary](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/) confirms overlap in self-modification and memory timescales. These do not establish mathematical equivalence to Nagare or an empirical ranking. RLS and conjugate gradient differ in state, update semantics and numerical costs even when connected to regression objectives.

[Causal abstraction](https://papers.neurips.cc/paper_files/paper/2021/hash/4f5c422f4d49a5a807eda27434231040-Abstract.html), [abstract primitive representations](https://proceedings.neurips.cc/paper_files/paper/2022/hash/d0241a0fb1fc9be477bdfde5e0da276a-Abstract-Conference.html), and [Transformer function-composition circuits](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0340088) prevent claiming transplantation, abstraction or composition as new on their own. [Schema formation in recurrent dynamics](https://www.nature.com/articles/s41593-023-01293-9) is especially relevant to the proposed development-of-operators framing.

Recent references were findable, including [September 2026 context-dependent specialization](https://link.springer.com/article/10.1007/s12559-026-10624-4) and the [November 26, 2026 Fast Weights Recurrent Transformer preprint](https://arxiv.org/abs/2611.36210). The former uses a specific two-pathway architectural scaffold; the latter is a recent preprint. Neither should be flattened into a claim that all unstructured shared media already achieve the proposed target.

The specification contains the broader source matrix. This was a targeted primary-source/abstract audit through December 11, not a systematic review through the end of December. No paper performance was independently replicated; no claim of first discovery is warranted. A distinctive combination remains a candidate contribution, not established novelty.

## Repository evidence versus the pasted narrative

The local core report explicitly documents N5k as input-keyed **and** adaptively gated, with symbol recommit and faded teacher assistance. It reports 0.974–0.998 full-state donor-following across development seeds, while activity-only interventions largely fail. These are earlier reported results, not fresh measurements here. Whole-synapse transfer does not locate an operation or show that unrelated functions survive.

The local `bench.jsonl` tail includes an N7 seed-100, kv=8 result: 0.946289 token accuracy and 0.660156 sequence accuracy. Thus the pasted narrative that the log ends at N5k does not describe this checkout. This audit did not establish a complete N7/N8 status inventory or modify their runs.

## What was actually tested

Each episode sampled new real-valued two-dimensional affine operations alpha and beta. Each received eight input/output demonstrations. Query inputs were unseen continuous vectors; an additional probe expanded input scale threefold. Query-time writes were disabled. Slow feature maps were fixed random orthonormal matrices; no offline model training occurred.

The sparse medium has 128 rows, eight incoming edges per row and a single shared fast-weight array. It receives a context-addressed six-dimensional affine feature basis embedded into 128 dimensions. Both operation updates affect overlapping physical storage, but their feature subspaces are explicitly supplied. Every row can represent the full six-dimensional task subspace when its local design has rank six. Full local RLS estimates the relation; the delta control gets a single normalized update per example.

Operator transplant uses the known feature geometry to solve for a change that adopts donor alpha and leaves recipient beta unchanged. This is a privileged linear-algebra intervention, not learned operator localization. After transfer, covariance statistics remain the recipient's and are never updated; continued learning after transplantation is untested. Composition uses an externally scripted operation sequence and external intermediate vector, not endogenous recurrent control or a learned NOW mechanism.

## Measurements

All numbers below are **relative RMSE**, lower is better. They are means across five seed means; zero means exact behavior. They are not classification accuracy or percentage success. The small explicit-control errors are floating-point residuals.

| Arm | Unseen application | Two-step composition | Four-step composition | Transferred alpha | Preserved beta |
|---|---:|---:|---:|---:|---:|
| Separate affine least squares | 7.40e-16 | 1.11e-15 | 1.47e-15 | 5.99e-16 | 7.46e-16 |
| Sparse shared RLS, degree 8 | 8.73e-5 | 1.45e-4 | 2.17e-4 | 7.82e-5 | 1.04e-4 |
| Sparse shared delta, degree 8 | 0.7997 | 0.8709 | 0.8665 | 0.7959 | 0.8060 |
| Sparse shared RLS, degree 4 | 0.3663 | 0.5177 | 0.6033 | 0.4572 | 0.4790 |
| Nearest-demonstration lookup | 0.4305 | 0.5571 | 0.6481 | 0.4382 | 0.4332 |

RLS degree-8 uncertainty, sample SD across five seed means: application 3.76e-5; two-step composition 5.98e-5; transfer alpha 2.01e-5; preserve beta 5.47e-5. This describes variability across five fixed geometries and their episode samples. It is not a query-level confidence interval or evidence of universal performance.

Both prespecified run gates passed: the explicit control was below 1e-8 and sparse RLS degree 8 was below 0.01 on all four primary metrics. Lookup did not solve unseen operator transfer. Failures of the one-pass delta arm and the rank-constrained arm were retained; no outcome-driven tuning was performed.

### Intervention and abstraction controls

For degree-8 RLS:

| Diagnostic | Relative RMSE | Interpretation |
|---|---:|---|
| Mixed donor-alpha → recipient-beta composition | 0.000154 | Selective change supports the intended mixed computation |
| Whole donor store: error against recipient beta | 1.43475 | Copying everything loses the recipient's unrelated operation |
| Randomly relocated transplant delta: donor-alpha error | 1.45847 | Arbitrary changes of the same size distribution do not transfer alpha |
| Same random patch: recipient-beta error | 0.34412 | Random patch also damages the unrelated operation |
| Zero fast weights | 1.00000 | Acquired weights are necessary in this constructed system |
| Different histories, same operations, future two-step behavior | 0.000125 | Finite-probe functional equivalence under supplied affine structure |
| Threefold-scale query application | 0.000105 | Generalization extends beyond the demonstration interval in this family |

Sham identity, finite outputs, full-rank demonstration designs, unseen queries, unchanged recipient state during evaluation, preserved caller inputs, explicit coefficient recovery, and selective geometry constraints all passed. These assertions execute within the full experiment and fail the run if violated.

### Cost and comparability

| Arm | Persistent acquired-state reals |
|---|---:|
| Explicit affine coefficients | 12 |
| Lookup examples (inputs and outputs) | 64 |
| Sparse delta degree 8 | 1,024 |
| Sparse RLS degree 4 | 2,560 |
| Sparse RLS degree 8 | 9,216 |

Counts exclude fixed feature maps, graph indices and temporary queries. There are no learned slow parameters in these controls. RLS stores 1,024 synapses plus 8,192 covariance entries. The explicit baseline is supplied the correct function family and separate storage; the shared model is also supplied that family through its query basis. The result is a counterexample to novelty-by-signature, not a fair efficiency contest between architectures. The degree-4 arm uses separately drawn geometry, so its difference cannot isolate degree alone; local rank deficiency is a plausible explanation, not a complete global capacity theorem.

## What can and cannot be concluded

Supported: sparse local regression can install reusable affine transformations in a shared array under favorable engineered geometry. Such transforms can be selectively replaced using privileged subspace information. Distinct acquisition histories can yield nearly equivalent future behavior on the tested probes. None of these measurements requires spontaneously developed organization.

Not supported: that Nagare acquires novel computational families; that learned slow weights contain no relevant prior structure; that the same physical resource spontaneously changes roles; that a learned functional present forms; that control is autonomous; that a discovered intervention generalizes; or that Nagare beats a close architectural baseline. The standalone model does not contain recurrent neural activity or a synaptic working-context mechanism. It also does not test natural sequential overwrite or post-transplant learning. “Replacement” here is selective intervention using an independently acquired donor.

Delta versus RLS is conditional on one pass, fixed initialization, fixed ridge and this feature scale. It is not evidence that delta learning cannot learn operations with repetition or training. A rank-four local store can still contribute to a useful global computation; the observed errors do not prove a universal impossibility result.

## Recommended next experiment

Keep the Nagare reference intact and add a new development-only runtime-operator track. The decisive improvement is to remove information supplied by this counterexample: learn the query geometry, discover interventions on separate localization episodes, freeze them for held-out tests, retain recipient values inside the tested medium, and remove externally prescribed intermediate retrieval steps.

Measure four claims separately: unseen operation parameters within a trained family; held-out compositions; held-out transformation families with sufficient identifying demonstrations; and autonomous execution. Compare teacher/recommit-matched fast-weight RNN, SRWM and explicit-memory controls before interpreting a win over a Transformer. Count all covariance, controller and working state, plus training/inference compute and tuning budget. Use budget curves when exact matching is unavailable.

Require selective donor-following **and** preservation of unrelated recipient behavior on conflicting, held-out cases. Mask/subspace selection must never see evaluation targets. Include wrong-operator, sham, whole-state, random and magnitude-matched interventions, and test subsequent learning. Demonstrate causal context-dependent reuse rather than inferring it from physical overlap.

The defensible research objective remains: can a sparse recurrent shared plastic medium *develop* reusable causal organization under these restrictions? This run demonstrates why the restrictions are necessary; it does not answer that stronger question.

## Verification scope and remaining risks

Following the test-strategy skill, checks target the highest-risk interpretive failures: oracle leakage, answer copying, loss of unrelated operations and hidden state mutation. The existing Nagare test suite was not rerun because production code was unchanged. The standalone full run is the experiment/integration check; its deterministic integrity assertions are the contract checks. No coverage percentage or flaky-test rate is claimed from one run. These exploratory checks belong in an optional research job rather than a production CI gate. Future Nagare integration must add task-protocol and frozen-slow-weight checks; ownership remains with the project maintainer until assigned.

Post-run verification independently reconstructed every summary aggregate from the 2,500 raw rows and matched both provenance hashes. Hand-calculated translation/scaling examples checked composition and selective replacement: alpha(x)=x+(1,2), beta(x)=2x gives (8,12) from (3,4); replacing alpha with x+(-1,1) gives (4,10), while beta alone remains (6,8). All checks passed, as did `git diff --check` for tracked changes; the added files were also read back successfully.
