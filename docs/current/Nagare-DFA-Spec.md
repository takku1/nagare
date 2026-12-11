# Nagare DFA: novelty audit and standalone experiment specification

Date: 2026-12-11. Status: exploratory development specification, written before the standalone run. Does not replace or freeze Nagare's existing confirmation protocol.

## Question and claim boundary

Can experience install operations in writable synapses that generalize to unseen inputs, compose, and transfer selectively while preserving unrelated operations? More demanding Nagare hypothesis: this organization develops in a sparse recurrent shared medium without supplied functional partitions, symbol canonicalization, intermediate supervision or prescribed retrieval steps.

The first question is a mechanism check; the second is the scientific target. Success on the first does not imply the second. “Dynamic Functional Abstraction” is a working hypothesis, not a priority claim. A novel integration requires comparative and causal evidence, not a list of familiar ingredients.

## Research assessment

Primary sources checked on 2026-12-11; targeted review, not systematic coverage or a patent search. Abstracts/publisher records establish overlap; they do not establish implementation equivalence or reproduce reported performance.

| Prior work | Established overlap | Consequence for Nagare |
|---|---|---|
| [Schlag et al., ICML 2021](https://proceedings.mlr.press/v139/schlag21a.html) | Fast-weight associative computation and delta updates; links to early fast-weight programmers | Do not claim a new associative update principle |
| [Ba et al., 2016](https://proceedings.neurips.cc/paper_files/paper/2016/hash/9f44e956e3a2b7b5598c625fcc802c36-Abstract.html) | Fast synaptic traces used by recurrent computation | Internally iterated retrieval alone is insufficient novelty |
| [Lazar et al., SORN 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2773171/) | Interacting local plasticity rules and recurrent self-organization | Self-organizing recurrent media are an established direction |
| [Irie et al., ICML 2022](https://proceedings.mlr.press/v162/irie22b.html) | Self-referential runtime weight modification | Mandatory close architectural comparator |
| [Miconi et al., ICML 2018](https://proceedings.mlr.press/v80/miconi18a.html) | Meta-trained plastic connections and rapid adaptation | Runtime acquisition alone is insufficient |
| [Graves et al., Nature 2016](https://www.nature.com/articles/nature20101) | Controller with writable external memory and structured tasks | Graph reasoning is a capability test, not automatically a novelty test |
| [MesaNet, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2c3d5a4eff20d24390a445762d61bfbb-Abstract-Conference.html) | In-context optimization using conjugate gradient | Local RLS is a different solver/locality choice, not a new optimization principle |
| [Nested Learning / Hope, Google primary summary, 2025](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/) | Nested optimization, self-modification and memory timescales | Compare assumptions and budgets; “strategic threat” is opinion, not evidence |
| [Masse et al., 2019](https://www.nature.com/articles/s41593-019-0414-3) | Synaptic and activity contributions to working memory | State-carrier interventions have relevant neuroscience precedent |
| [Geiger et al., NeurIPS 2021](https://papers.neurips.cc/paper_files/paper/2021/hash/4f5c422f4d49a5a807eda27434231040-Abstract.html) | Interchange interventions and causal abstraction | Transplantation itself is established methodology |
| [Ito et al., NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/d0241a0fb1fc9be477bdfde5e0da276a-Abstract-Conference.html) | Abstract primitives and novel composition | Reusable representations alone are insufficient |
| [Tang, Lake & Jazayeri, 2026](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0340088) | Transformer circuit for function composition | Transformer composition is a substantive competitor |
| [Goudar et al., 2023](https://www.nature.com/articles/s41593-023-01293-9) | Schema reuse and weight-driven changes in recurrent dynamics | Study development and reuse, rather than equating them with recall |
| [Autonomous retrieval, 2025](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2025.1655701/pdf) | Associative autonomous retrieval research | Replay/retrieval needs closer comparison before a novelty claim |
| [Hao et al., September 2026](https://link.springer.com/article/10.1007/s12559-026-10624-4) | Specialization in two parallel pathways merged by cross-product | Its architectural scaffold matters; not evidence for arbitrary unstructured graphs |
| [Fast Weights Recurrent Transformer, November 2026 preprint](https://arxiv.org/abs/2611.36210) | Sparse learned refinement of fixed-size KV memory | Recent preprint, not an established peer-reviewed result |

No reviewed source establishes the exact full Nagare target; that is an absence of confirmation in this bounded search, not proof that no precedent exists. The supplied audit's broad “established” labels should not be read as universal equivalence theorems. The cutoff is December 11, not all of December 2026. Billion-parameter and superiority claims are not independently verified here.

## Local evidence and corrections

Inspected local `Nagare-Core-Report.md`, `nagare-research-directions.md`, `rdm/core.py`, `experiments/transplant_mid.py`, and tail of `results/bench.jsonl`. Core report states N5k includes BOTH input keying and adaptive plasticity. It also explicitly identifies symbol recommit and faded gate supervision as engineered aids. Full-state transplantation does not isolate an operator. Its conclusion that synapses carry the intermediate should be understood relative to those interventions, not as proof that activity never matters.

The local benchmark log already contains an N7 seed-100 row (0.946289 token accuracy, 0.660156 sequence accuracy on kv=8). Thus the pasted statement that the log ends at N5k is stale for this checkout. This is not a fresh N7/N8 validation. Existing runs and confirmation seeds must remain untouched.

## Stage A: standalone falsification-oriented mechanism check

Implement an independent NumPy experiment under `nagare/standalone/dfa_audit/`; import no Nagare training code and modify no production architecture. It tests a deliberately engineered counterexample to an overly permissive success criterion.

Environment: two independently sampled affine operations on real two-vectors, T(x)=Mx+b. This differs from the modulo-16 illustration: ordinary linear regression cannot correctly model modular wraparound. Each operation receives 8 distinct random demonstrations. Each design [x1,x2,1] must have rank 3. Random coefficients differ each episode; no offline training. Test inputs are independent continuous draws, including values outside the demonstration interval. Family knowledge is built into the feature map; this is new parameters within a known family, not discovery of new function families.

Fixed shared geometry: N=128, degree=8, six orthonormal feature directions Q, two orthonormal output directions V, fixed random graph. Query is Q times a six-vector containing [x1,x2,1] in the selected operation's three coordinates. Each row fits the local query to the corresponding component of Vy. Both operations touch the same physical edge array, but are deliberately separable in feature space. This is a supplied functional partition despite distributed physical storage.

Arms: local full RLS (ridge 1e-6, no forgetting), normalized delta update (eta=1, denominator 1+local energy, one pass), explicit separate affine least-squares fits, and nearest-demonstration lookup. Same demonstrations, queries and task coefficients for all arms. These are mechanism controls, not faithful Ba/SRWM/MesaNet implementations or matched-budget architecture comparisons. RLS covariance costs N*k*k additional reals; delta lacks this state. A degree-4 RLS ablation tests insufficient local feature rank.

Evaluation: unseen-input error; composition alpha→beta and beta→alpha, and four-operation alternating chains; selective alpha transfer into a recipient with different operations; unrelated beta preservation; whole-store transfer; no-op sham; equal-edge-count random patch. Freeze write state for all queries. Compose through an explicitly scripted loop with operation labels. No intermediate target is fed to a model, but the sequence of retrieval steps is externally provided.

Selective transfer is an ORACLE geometry control: for each row let B=Q[neighbors,:], C=(S_donor-S_recipient)B, set beta columns of C to zero, then deltaS=C pinv(B). This supplies operator identity and its feature subspace; it is not discovered localization. Recipient input arrays are independently retained. Whole-store replacement must generally change beta; an edge-shuffled patch tests whether arbitrary copying suffices. Replacement uses a fresh separately acquired alpha donor through the same intervention, not natural online overwrite learning. Report this distinction.

Functional equivalence check: independently acquire the SAME operators from distinct demonstration histories, then compare their responses to unseen future operation chains. Measure behavior, not hidden-state similarity. The standalone realization uses an external current-value argument rather than a shared working-context mechanism.

Run 5 development seeds (3100–3104), 100 independent recipient/donor episodes each, 32 query vectors per episode. Do not consume repository confirmation seeds. Raw JSONL retains per-episode metrics; summary JSON gives seed means and mean ± sample SD across seed means. Query-level observations are not independent replications. No statistical superiority or significance claim.

Pre-run gates: explicit affine least-squares control must have relative RMSE <1e-8 for application/composition/transfer/preservation; lookup must not approach exact unseen transfer. Sparse RLS mechanism gate is relative RMSE <=0.01 on unseen application, two-step composition, target transfer and beta preservation, using the mean across seed means. Gate failure is a valid finding. Four-step/OOD/rank/random-patch/equivalence are diagnostics. Accuracy is not used for continuous outputs. Relative RMSE = sqrt(MSE(pred-target)/(mean(target^2)+1e-12)).

Integrity checks: rank and demonstration/query disjointness, independent task coefficients, independent oracle affine arithmetic, query-state immutability, zero-write ablation, sham identity, coefficient recovery of explicit control, selective intervention constraints, finite outputs, and script/spec SHA256 provenance. No retries or tuning based on full-run outcomes; retain failures.

## Stage B: actual Nagare research program (not executed by Stage A)

Adapt N128 with context-conditioned endogenous queries and frozen slow weights at episode evaluation. Compare existing engineered N5k reference, latent recommit, no-write, activity-only, shared versus separate store, Ba-style recurrent fast weights, SRWM, differentiable plasticity, and explicit regression/memory; add DNC/Hope only with faithful documented small implementations. Match demonstrations, teacher/recommit access, parameter count, persistent state INCLUDING RLS statistics, total inference operations, training samples, and hyperparameter search. If exact matching is impossible, publish budget curves. Measure retention, replacement, longer chains, held-out operation families with identifiability checks, and autonomous execution separately.

Discover transplant masks/subspaces using development episodes only; freeze them before held-out inputs, histories and operation assignments. Require donor-following on conflicting outputs and recipient-value/unrelated-operation preservation jointly. Compare random, magnitude-matched, sham, wrong-operator and whole-state interventions; include compensation/rescue and state-distribution checks. Distinguish content loss from operator loss. Stronger dynamic reuse requires causal overlap and context-specific double dissociation, not merely a shared matrix.

Define functional equivalence relative to a specified distribution of future probes, horizon and distance; finite tests cannot establish universal equivalence. Separate acquisition of unseen parameters, novel composition and genuinely held-out function families. A supplied affine basis already contains the hypothesis class. Claim autonomous organizational development only after removing supplied partitions and canonicalization, measuring developmental trajectories, and obtaining matched-baseline advantages on held-out episodes. Equal conventional-baseline performance weakens distinctiveness; failure of actual Nagare at a fixed budget only rejects that tested configuration.
