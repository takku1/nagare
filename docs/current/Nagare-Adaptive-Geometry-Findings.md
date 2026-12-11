# Adaptive computational geometry: DFA-1 through DFA-4 findings

Date: 2026-12-11. Status: standalone engineering milestone complete; original Nagare development hypothesis **INCONCLUSIVE**.

## Decisive result

The experiments support investigating geometry, but they also provide a stronger conventional explanation to beat. Matched geometry shows that local rank, conditioning and target compatibility independently affect acquisition. An ordinary episodic neural-feature learner substantially improves few-shot generalization to unseen primitive pairs. Neither result demonstrates that Nagare reorganizes computational capabilities at runtime.

The best next step is a controlled three-phase runtime experiment in the actual recurrent medium, with fixed-feature RLS and a conventional adaptive-feature learner as substantive controls. Further optimization of the standalone feature reference is unlikely to resolve the original hypothesis.

## What was delivered

- [Pre-run adaptive-geometry specification](Nagare-Adaptive-Geometry-Spec.md), preserved unchanged throughout both runs.
- [Capacity and replay executable](../../nagare/standalone/adaptive_geometry/capacity.py), raw [capacity rows](../../nagare/standalone/adaptive_geometry/capacity_results/capacity.jsonl), [budget rows](../../nagare/standalone/adaptive_geometry/capacity_results/budgets.jsonl), and [summary](../../nagare/standalone/adaptive_geometry/capacity_results/summary.json).
- [Learned-feature executable](../../nagare/standalone/adaptive_geometry/representation.py), raw [episode rows](../../nagare/standalone/adaptive_geometry/representation_results/episodes.jsonl) and [summary](../../nagare/standalone/adaptive_geometry/representation_results/summary.json).
- [Independent verifier](../../nagare/standalone/adaptive_geometry/verify.py): eight passing numerical/artifact tests.
- [Separate DFA-5 runtime coupling protocol](Nagare-Runtime-Coupling-Protocol.md), incorporating the user's later context without changing the running experiments.

Stage A source/spec hashes still match its original results. No Nagare model, baseline, training schedule or existing benchmark artifact was modified. All new implementation is under `nagare/standalone/adaptive_geometry/`; new documents are under `docs/current/`.

## Research refinement

The geometry hypothesis intersects established representation meta-learning. [Tripuraneni et al.](https://proceedings.mlr.press/v139/tripuraneni21a.html) studies shared low-dimensional representations and improved acquisition of new regression tasks. [ALPaCA](https://arxiv.org/abs/1807.08912) learns neural feature encodings for efficient online regression. [Robust Frequent Directions](https://jmlr.csail.mit.edu/beta/papers/v20/17-773.html) supplies relevant precedent for compressed second-order learning. These primary records/abstracts were inspected; their experiments were not replicated.

Consequently, “learn geometry that makes new tasks easier” cannot be treated as the destination or a novelty claim. The distinguishing research target is runtime change in shared computational organization that causally improves future learning and computation beyond those controls.

The low-rank proposal needed an explicit approximation rule. The tested sketch approximates precision H=D+UU^T and applies its inverse via Woodbury. D is positive; U has rank two. It compresses incoming directions using SVD and adds the discarded residual diagonal to D. This is a defined heuristic, not exact RLS or a faithful Frequent Directions algorithm. A learned diag(p)+UU^T inverse could be useful, but this run does not test that alternative or learn a preconditioner.

## DFA-1: capacity, conditioning and compatibility

Completed the specified factorial: four neuron counts, six degrees, four simultaneous-operation counts, four geometry modes, four update rules, three seeds and two episodes. That is **9,216 arm/configuration rows**, each with six demonstrations per operation. Neighbor sets are strict prefixes of the same per-row random permutation; queries, targets and demonstrations are identical across degree and update comparisons.

Global delta eta was calibrated on separate seeds 4050–4051. The selected value, 1.5, was the best of {0.25,0.5,1,1.5}; it lies on the search boundary, so these results do not establish globally optimal delta tuning. Evaluation seeds were 4100–4102. Precision ridge was fixed at 1e-3. Results are exploratory screening, with only six episodes per factorial setting and three independent seed-level aggregates.

### Rank is necessary for arbitrary local targets, but not sufficient for accurate acquisition

N=128, two independently addressed operations, averaging six episode results per arm. Values are relative RMSE, lower is better.

| Degree | Mean local rank | Delta | Diagonal precision | Rank-2 precision sketch | Full RLS |
|---|---:|---:|---:|---:|---:|
| 2 | 2 | 0.9298 | 0.7184 | 0.6974 | 0.6974 |
| 4 | 4 | 0.8716 | 0.5406 | 0.4229 | 0.4062 |
| 6 | 6 | 0.8223 | 0.4574 | 0.2846 | 0.1620 |
| 8 | 6 | 0.7742 | 0.4032 | 0.1887 | 0.0590 |
| 12 | 6 | 0.7038 | 0.3624 | 0.1314 | 0.0238 |
| 16 | 6 | 0.6525 | 0.3329 | 0.0894 | 0.0137 |

The degree-6 through degree-16 maps have the same rank, yet full-RLS error continues to fall. Thus rank does not explain the whole performance curve. Conditioning, local feature energy, ridge bias and the distribution of examples still matter. This run does not independently identify the causal contribution of each of those remaining factors.

### Compatibility matters as much as overlap

N=128, degree=8, two operations; means across the same six episodes per mode.

| Geometry | Local rank | Effective condition, mean | Delta | Diagonal | Sketch | RLS |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 6 | 7.27 | 0.7742 | 0.4032 | 0.1887 | 0.0590 |
| Correlated | 6 | 178.03 | 0.7976 | 0.7366 | 0.7471 | 0.6630 |
| Shared, compatible targets | 3 | 2.38 | 0.6031 | 0.1143 | 0.0023 | 0.0074 |
| Shared, conflicting targets | 3 | 2.38 | 0.7981 | 0.7414 | 0.7812 | 0.7492 |

The shared modes have identical rank and query geometry but very different target compatibility. Their low effective condition is calculated only on nonzero singular values; full-column condition is undefined/infinite because there are six nominal columns but rank three. Raw spectra and explicit rank-deficiency markers are retained in the artifact.

This is a concrete counterexample to “organization should make everything orthogonal.” Compatible sharing can help. It is also a counterexample to explaining accuracy from query angle or rank alone. Conflicting identical addresses lack information needed to select different targets in this stateless model; that is an intentionally ambiguous negative control.

Both shared cases are supplied by the generator. These results do not show that a model discovered when to share. The sketch's small held-out advantage over full RLS in the compatible shared cell is an implicit-regularization/sample effect, not evidence of a better least-squares optimizer.

### Optimization and interference checks

Full RLS matched an independently constructed local batch-ridge solution across every tested configuration; maximum relative coefficient discrepancy was **4.55e-12**. Its training-objective gap was at floating-point scale. This verifies the implementation's intended regression objective, not the scientific hypothesis or held-out optimality.

Each write's immediate task-loss changes were recorded on all diagnostic operations, including damage and benefit. These probes never updated state. The summary contains directed interference matrices and per-write trajectories, so final accuracy need not stand in for interference. A negative off-diagonal loss change can reflect compatible learning under supplied features; it does not by itself establish a shared primitive.

## DFA-2: replay helps, but this sweep does not erase RLS's advantage

Completed **576 budget-curve rows**. Below is the prespecified N=128, degree=8, two independent-operation subset, first episode from each seed. These differ from DFA-1 means because DFA-1 includes two episodes.

| Method | Passes over the same examples | Arithmetic proxy | Application relative RMSE | Mean objective gap to batch ridge |
|---|---:|---:|---:|---:|
| Delta | 1 | 104,448 | 0.7504 | 6.5661 |
| Delta | 2 | 208,896 | 0.6251 | 4.2818 |
| Delta | 4 | 417,792 | 0.4979 | 2.6443 |
| Delta | 8 | 835,584 | 0.3813 | 1.5744 |
| Delta | 16 | 1,671,168 | 0.2766 | 0.8808 |
| Diagonal precision | 1 | 153,600 | 0.3147 | 1.5121 |
| Rank-2 sketch | 1 | Not assigned | 0.1522 | 0.3879 |
| Full RLS | 1 | 620,544 | 0.0411 | approximately zero |

At the full-RLS proxy budget, four-pass delta is the highest sampled delta point at or below budget, leaving 202,752 proxy operations unused. It does not match RLS here. Sixteen-pass delta improves further but exceeds that budget. These are proxy-budget curves, not exact FLOP or hardware matching. The sampled pass grid leaves gaps; no interpolation was used to manufacture a matched result.

Regularization also differs: RLS solves a ridge objective; delta replay does not explicitly decay toward that same objective. The findings therefore support a convergence/efficiency difference at tested settings, not a complete capability separation. A regularization-matched iterative solver is included in the next protocol.

### The sketch saves state but is slower in this implementation

At N=128, degree=8:

| Method | Acquired state reals | Actual float64 bytes | Hypothetical FP32 equivalent |
|---|---:|---:|---:|
| Delta | 1,024 | 8 KiB | 4 KiB |
| Diagonal precision | 2,048 | 16 KiB | 8 KiB |
| Rank-2 precision sketch | 4,096 | 32 KiB | 16 KiB |
| Full RLS | 9,216 | 72 KiB | 36 KiB |

The sketch uses 2.25 times less persistent acquired state than full RLS at this degree. The Python/NumPy implementation also performs a batched SVD per write. On the highlighted independent budget cell, its measured update time was approximately 6.67 ms versus 0.72 ms for full RLS—roughly nine times slower. The timings exclude diagnostic reads, are tiny-kernel measurements and are not a production performance claim. They reject any assumption that compressed state automatically means faster plasticity.

Fixed query maps, graph indices, decoder and transient solver buffers are excluded from these acquired-state counts. The earlier Stage A storage table and the user's FP32 equivalents describe hypothetical FP32 storage; its NumPy implementation also used float64. The state ratio remains valid, but actual bytes are double the FP32 equivalent.

## DFA-3/4: useful learned transferable geometry in a conventional reference

The reference has a shared 552-parameter neural encoder and explicit per-task ridge heads. Offline episodic optimization updates the encoder; evaluation freezes it and fits only the heads. The predictor receives demonstrations, not operation identities, primitive labels or decompositions. This removes supplied orthogonal operation partitions but retains explicit task-level head allocation.

Hidden tasks are ordered pairs from eight nonlinear primitives acting on a hidden two-dimensional projection of eight-dimensional input. Each seed uses 40 training, 8 validation and 16 held-out pairs. Both positions of every primitive occur in training; pair frequencies are not perfectly balanced. Validation is recorded, never used for early stopping. All primitives are familiar; only pairings and examples are held out. This is not generalization to wholly unseen primitive families.

There were 400 fixed optimizer steps per trained arm per seed, batch size four tasks. Two arms were trained per seed: the target-library encoder and an identical encoder trained on an unrelated library and input projection. A third encoder kept the same random initialization. The complete evaluation generated **41,472 episode/arm rows** across three seeds, three checkpoints, four support counts, sixteen held-out pairs and twelve support histories per setting. Each task head stores 18 real coefficients; cached support costs 10 reals per demonstration. The generic shared encoder does not make these heads a shared synaptic medium.

### Held-out-pair application, final checkpoint

Mean relative RMSE across seed means:

| Reference | 2 demonstrations | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| Target-library learned features | 0.5872 | **0.3291** | 0.2331 | 0.1881 |
| Frozen random features | 0.9027 | 0.8945 | 0.7794 | 0.5428 |
| Unrelated-library trained features | 1.1056 | 1.2946 | 0.9208 | 0.7862 |
| Direct ambient linear regression | 0.8908 | 0.7791 | 0.7574 | 0.3844 |
| Oracle latent projection + quadratic features | 0.8452 | 0.7218 | 0.5999 | 0.3500 |
| Constant zero | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

At four demonstrations, learned relative RMSE was **0.3291 ± 0.0115** sample SD across three seed means, compared with **0.8945 ± 0.0247** for frozen features and **1.2946 ± 0.1170** for unrelated-trained features. Every seed favored the target-library features. Improvements in mean relative RMSE were 63.2% and 74.6%, respectively, exceeding the prespecified 10% exploratory threshold against both controls. This is not a significance test or independent Nagare confirmation.

The mean per-episode absolute MSE at four demonstrations was 0.03364 for learned features, 0.20329 for frozen features and 0.46690 for unrelated features, with identical mean target energy 0.20795. Mean relative RMSE is averaged within episodes then seeds, so it should not be reconstructed as sqrt(mean MSE / mean energy).

The oracle projection is useful supplied geometry but its quadratic basis does not contain the exact two-layer tanh family. Beating it does not establish superiority over an exact generative oracle. The unrelated control's poor transfer suggests domain mismatch can hurt; its optimization on another domain is not a neutral guarantee of equal representation quality.

### Developmental trajectories and equivalence limits

At four demonstrations, target-library relative RMSE changed **0.8945 → 0.4667 → 0.3291** at updates 0, 100 and 400. This is OFFLINE representation learning. Correctness-normalized history discrepancy changed **0.9768 → 0.5431 → 0.3870**. The zero predictor had exactly zero history discrepancy while remaining behaviorally wrong. Correctness and equivalence must therefore remain joint measurements.

Neither the 0.329 error nor the remaining 0.387 history discrepancy justifies calling the representations exactly abstract or functionally interchangeable. They show improved, imperfect few-shot prediction in a familiar family.

### Frozen feature lesion: generic dependency, not primitive discovery

A single feature was selected for greatest training-task lesion damage, then fixed before testing. Selected versus mean other-feature held-out MSE increases were:

| Seed | Selected feature | Selected lesion | Mean other lesions |
|---|---:|---:|---:|
| 5100 | 4 | 0.01680 | 0.01266 |
| 5101 | 7 | 0.11513 | 0.01323 |
| 5102 | 2 | 0.05713 | 0.01578 |

The feature selected on training tasks matters to held-out behavior, especially on two seeds. That is ordinary causal feature dependence. This probe does not target a known shared component, preserve independent components or establish a double dissociation. Coordinate lesions are basis dependent; no recovered primitive library or selective computational reuse is claimed.

## Verification and provenance

Both runs completed without numerical assertion failures. Eight independent verification tests passed in 5.52 seconds: delta and RLS cross-query effects; dense versus Woodbury inverse; positive sketch precision; independent batch-ridge equivalence; nested neighborhoods and compatible/conflicting fixtures; acquired-state byte accounting; raw-row uniqueness and summary reconstruction; task split/constant-zero/frozen-control checks; and original Stage A preservation (some checks are grouped within tests).

Raw and summarized values were reconciled from disk. The capacity run took 75.71 seconds and the feature run 13.30 seconds, excluding process startup and the separate verifier. Python 3.12.10, NumPy 2.2.6 and PyTorch 2.15.0+cpu. BLAS/OpenMP and Torch thread counts were limited to one for these runs.

| Artifact | SHA256 |
|---|---|
| Frozen pre-run specification | `0726b164803bee2e63d5d16e5b11de61f04dc307f8c6d6bac7326b86451c31ab` |
| Capacity source | `b4d660e31cc54ec23382c2ca0dfdfc1811ac2cbb0c8ef0cd1cd67907a7cf4586` |
| Feature source | `65235eeb97e6017960ee684a34583455ccc97748de36b37e850ff41e917f4faa` |

The original Nagare test suite was not rerun because production code was unchanged. No plot was generated: the installed Matplotlib binary was incompatible with NumPy 2, and changing the user's environment was unnecessary for the tabulated results. This plotting limitation does not affect NumPy/PyTorch measurements or verification.

## Worklist and research checkpoint

| Claim/gap | Scoped result | Remaining uncertainty | Next discriminating action |
|---|---|---|---|
| Geometry affects acquisition | **SUPPORTED** in supplied standalone geometry | Causal roles of energy, rank, conditioning and ridge not fully separated | Expand independent seeds and sweep correlation strength around transitions |
| Delta replay erases RLS advantage | **Not supported at tested settings** | Sparse replay grid and objective mismatch | Compare regularization-matched iterative solvers at measured budgets |
| Compressed precision is an efficient substitute | **PARTIAL**: saves state; slower kernel | Different compression rules and implementations may improve tradeoff | Test a cheap factor update before integrating into Nagare |
| Offline learned geometry helps new task acquisition | **SUPPORTED** in conventional reference | Familiar-library dependence, task heads, pair-split structure | Retain this reference as a control; avoid optimizing it into the research destination |
| Primitive discovery/shared causal computation | **INCONCLUSIVE** | Generic lesions do not establish selective causal reuse | Localization-held-out subspace interventions and structural holdouts |
| Runtime geometric reorganization in Nagare | **UNTESTED** | Requires actual recurrent-medium phase experiment | Implement the separate DFA-5 generator and conventional controls, then a new N128 arm |
| Autonomous computational organization | **OPEN** | No endogenous operator-selection experiment | Keep separate until runtime/recurrent reuse is established |

The user's later proposal strengthens the next target: experience changes computational relationships, which improves subsequent learning. The [separate follow-up protocol](Nagare-Runtime-Coupling-Protocol.md) specifies changing A/B versus A/C sharing, restoration, no-write counterfactuals, preservation and causal channel interventions. It also records why changed RLS covariance or a prettier coupling matrix alone cannot complete that claim.

There are no pending experiments from these two runs and no production mutations to reconcile. The unresolved research question is preserved explicitly; completing these controls does not resolve it by substitution.
