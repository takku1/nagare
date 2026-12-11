# Recursive geometry in Nagare: completed development screen

Date: 2026-12-11. Actual Nagare sparse recurrent dynamics, not the standalone regression architecture. **Mechanism verified; acquisition advantage not supported at the tested budget. Original organizational hypothesis remains open.**

## Main result

Shared synaptic feedback changes addresses in the intended way, and its memory/addressing contributions can be separated exactly. That effect did not improve the tested three-phase task. At the prespecified gamma=0.5, phase-2 mean squared error was **0.24275**, versus **0.23704** with external queries and **0.24190** with a separate plastic query store. Every seed favored external queries over gamma=0.5 shared feedback. The prespecified benefit criterion failed.

Existing trained N5k checkpoints provide a second, independent warning: stronger untrained recursive feedback damages established composition and reselection. These results justify keeping recursive feedback experimental; they do not establish that recursive addressing can never help after better matched training.

## Deliverables

- [Pre-run specification](Nagare-Recursive-Geometry-Spec.md).
- [Experimental actual-medium subclass](../../nagare/rdm/recursive_geometry.py); existing `rdm/core.py` was not edited.
- [Three-phase generator](../../nagare/experiments/recursive_geometry/environment.py), [trainer/evaluator](../../nagare/experiments/recursive_geometry/run.py), [isolated numerical tests](../../nagare/experiments/recursive_geometry/test_local.py), and [artifact/counterfactual auditor](../../nagare/experiments/recursive_geometry/audit_results.py).
- [Validated summary](../../nagare/results/recursive_geometry/validated/summary.json), [historical evidence manifest](../../nagare/results/recursive_geometry/validated/repository_evidence.json), [existing-checkpoint sensitivity](../../nagare/results/recursive_geometry/validated/checkpoint_sensitivity.json), [independent audit](../../nagare/results/recursive_geometry/validated/independent_audit.json), and [single-write decomposition](../../nagare/results/recursive_geometry/validated/single_write_decomposition.json).
- Per-seed raw continuous evaluations and round-level mechanism records under `nagare/results/recursive_geometry/validated/`; trained new-task weights and original pilot artifacts remain in its parent directory.

The second agent's existing Nagare tests were not invoked, interrupted or modified. This work used one CPU thread and new paths, and did not write to existing benchmark logs or checkpoints. Source hashes were checked before and after evaluation to detect concurrent changes.

## How the rest of the repository changed the experiment

The evidence manifest contains 16 source snapshots, with byte hashes, JSONL row counts and representative records. It covers current theory, Nagare experiments, the brain synthesis and archived OSC/UCA work. It is a targeted review, not an exhaustive audit of every repository file, and historical rows are not presented as fresh replications.

| Repository evidence | Implication for this experiment |
|---|---|
| [Core report](Nagare-Core-Report.md): N5k includes input keying **and** adaptive rates; recommit and teacher assistance are engineered | Keep the write/rate law fixed; avoid attributing all behavior to addressing; disable discrete recommit in the continuous diagnostic |
| `nagare/results/nb1_amnesia.jsonl` and [brain synthesis](../../brain/SYNTHESIS.md): storage, decodability and causal presence need separate tests | Measure whether writes matter, keep recurrent activity in the system, and use cloned causal paths rather than a representation probe alone |
| `release_probe.jsonl`: stale information and release timing | Record error against the old mapping in phase 2 and unchanged-operation preservation |
| `interference.jsonl`: endpoint gradient relationships differ across seeds and task pairs | Report seed-level outcomes and learning curves; do not infer runtime compatibility from one final gradient cosine |
| `s3b_frozen.jsonl`: frozen-fabric bg4 accuracy 1.0 across seeds 100–102, but distract16 approximately 0.49–0.53 | Add a no-write condition; task success alone need not establish adaptive medium use |
| [Archived OSC geometry summary](../../archive/osc/results/geometry_summary.json): 135 rows, canonical criterion false | Do not resurrect oscillation/geometric descriptions as mechanism evidence |
| [Archived OSC geo2 summary](../../archive/osc/results/geo2_summary.json): 250 rows, `C3_mechanism_is_causal=false` despite successful performance criteria | Require direct causal channel controls, not another successful geometric benchmark |
| [UCA binding/phase research](../../archive/uca-tests/research/04-binding-and-phase.md) | Binding and contextual routing have conventional solutions; keep substantive controls |
| `unified.jsonl`: completed N7 N128 held-out composition at 0.813, 0.684 and 0.968 for seeds 100–102 | Sparse addressing has real mixed development outcomes; no claim that N7 is uniformly better or still wholly pending |

The pilot snapshot read 2,592 unified rows; the later validated snapshot read 2,646 as the other agent's work changed that file. The snapshot also covers 60 NB1 rows, 30 frozen-fabric rows, 576 DFO rows, 192 no-oracle rows and 266 report-probe rows. Its hashes identify the actual versions read; the live repository can continue changing. No N8 failure is inferred from missing completed measurements. Archived brain conclusions are historical interpretations, not new biological validation.

## What changed in the actual medium

The new class subclasses `rdm.core.Nagare`, retaining its sparse edge store, recurrent activity, slow masked recurrence, input-transition delta writes, retention and optional input-gated rates. It mirrors the input-keyed step in a separate file so the other agent's core remains untouched. Gamma-zero outputs and common-parameter gradients match the existing implementation within the specified tolerances.

The shared query is:

    q(S,d) = d + gamma tanh((A⊙S)d).

The residual form makes gamma=0 the existing input-keyed baseline. The key cached for the next write is the query actually used, preserving read/write address consistency. This changes later write addresses when gamma is nonzero but keeps the local update rule unchanged.

For the continuous task, NOW and symbol recommit are disabled, no teacher is used, and an ordinary shared 8→32→128 continuous adapter supplies the drive. The inherited 128→2 readout predicts outputs. This is a diagnostic arm of the actual medium, not unchanged N5k. The separate existing-checkpoint experiment retains the full N5k NOW/recommit machinery.

G0 uses external queries; G1 adds an offline-trained low-rank query map; G2 uses a separately updated plastic query trace; G3 shares S between query feedback and retrieval; G4 freezes the query-side store after phase 1; G5 cyclically permutes feedback, preserving its norm. G4's freeze timing is an oracle diagnostic intervention, not a learned boundary detector.

All arms use the same main-store delta/retention law and the same trained slow parameters. G2 has an additional trace update and state. G1 has active slow query-map parameters. They are mechanism controls, not independently optimized, exactly matched-budget architectures.

## Existing N5k checkpoints: paired sensitivity

Three read-only N128 checkpoints, seeds 100–102; 128 examples per task/checkpoint. Same examples for each gamma. Means below are accuracy, higher is better.

| Gamma | Held-out two-operation composition | Reselection |
|---|---:|---:|
| 0 | 0.9844 | 1.0000 |
| 0.1 | 0.9870 | 1.0000 |
| 0.25 | 0.9661 | 0.9896 |
| 0.5 | 0.7786 | 0.8307 |
| 1.0 | 0.4740 | 0.3828 |

All gamma-zero parity checks passed, maximum absolute logit difference below 1e-5. The tiny improvement at 0.1 is approximately one example over all three composition batches and is not evidence of an acquisition advantage. These weights were trained without recursive feedback; nonzero gamma is an out-of-training-distribution intervention. The decline establishes sensitivity to the added feedback, not an architecture-wide impossibility result.

## Three-phase DFA-5 results

Operations A–D share matrix components in different pairings before/after a change, with independent residual matrices and offsets. Phase 3 restores the original mappings. A fifth operation remains unchanged; cue assignments are counterbalanced. The medium receives example query/result token pairs, not primitive, sharing or phase labels. All changed cues receive observations before adaptation is scored.

Training: three seeds, 300 Adam updates each, batch eight. A balanced mixture gives 75 updates to each G0/G1/G2/G3 policy; nonzero training gamma alternates 0.25/0.5. All policies share one slow model per seed. Mean training loss over the first versus last 50 updates changed 0.341→0.254, 0.342→0.267 and 0.360→0.260. This is a small, incompletely fitted mechanism screen, not convergence training for each architecture.

Evaluation: twenty episodes per seed, changing/stationary/fresh regimes, four examples per cue per phase, and frozen slow weights. Training used two examples per cue per phase; this evaluation-length change is another generalization demand. Diagnostic query inputs are unseen and fixed across acquisition checkpoints. There are **27,000 raw evaluation rows**, **720 round-level channel records** and **30 existing-checkpoint rows**.

### Phase-2 acquisition and preservation

Scores average MSE after 1, 2, 3 and 4 new examples per cue, first within episodes then seeds. Lower is better. Parentheses give sample SD across three seed means where shown. “Unchanged E” refers to the episode's counterbalanced stable cue, not a fixed input label.

| Arm | Gamma | Acquisition MSE | Unchanged E MSE |
|---|---:|---:|---:|
| G0, no writes or decay | 0 | 0.34606 | 0.21057 |
| G0, external query | 0 | **0.23704 (0.03022)** | 0.20955 |
| G1, offline query map | 0.5 | 0.23599 | 0.20914 |
| G2, separate plastic query trace | 0.5 | 0.24190 (0.03099) | 0.20964 |
| G3, shared feedback | 0.1 | 0.23660 | 0.20991 |
| G3, shared feedback | 0.25 | 0.23722 | 0.20994 |
| G3, shared feedback | 0.5 | **0.24275 (0.03072)** | 0.20762 |
| G3, shared feedback | 1.0 | 0.26730 | 0.21073 |
| G4, phase-1 query snapshot | 0.5 | 0.24293 | 0.21110 |
| G5, scrambled feedback | 0.5 | 0.24414 | 0.19940 |

Writes matter: G0 improves acquisition MSE by about 31.5% versus the no-write condition. That validates a fast-memory contribution in this task. It does not imply developed organization.

G3 at the primary 0.5 coupling is approximately 2.4% worse than G0 and 0.35% worse than G2. Its per-seed MSEs are 0.27638, 0.21616 and 0.23570, compared with G0's 0.27080, 0.21253 and 0.22780. Preservation passes the declared tolerance, but acquisition fails the >=10% improvement requirement. The small 0.1 difference and G1's small difference are exploratory observations, not replacement primary settings or established wins.

The similar G3/G4 results provide no evidence that continued query-side adaptation is necessary for good performance. G4 and G3 match exactly throughout phase 1 after validation of the snapshot control.

### Restoration and composition

For external queries, phase-3 acquisition MSE is 0.24095 with restored mappings, 0.24077 in the stationary control and 0.28526 with fresh mappings. For shared feedback at 0.5 the corresponding values are 0.24801, 0.24660 and 0.29244. Restoration is easier than fresh fitting here, but both systems show that pattern; it is not distinctive geometric recovery. Exposure, familiarity and retention remain conventional explanations.

After four examples per cue, phase-2 two-step composition MSE is 0.27044 for G0 and 0.27963 for G3 at 0.5. The intermediate prediction is explicitly re-encoded for the next externally selected operation while recurrent activity is carried forward. This does not establish autonomous operator selection or fully internal latent composition.

Absolute errors, target energies, relative RMSE, old-mapping error and complete acquisition curves are retained in raw rows. At the phase-2 endpoint, mean target energy is 0.30571, while G0/G3 application MSE is 0.23814/0.24404. The task remains far from solved by these new-task checkpoints.

## Generator discrimination: what conventional controls establish

All three conventional controls receive the same observations and affine family knowledge. They have separate task fits and do not learn geometry. The phase oracle additionally receives the phase boundary as a diagnostic ceiling.

Phase-2 MSE after four examples per cue:

| Control | Mean | Median across episodes |
|---|---:|---:|
| All accumulated examples per cue | 0.10099 | 0.06269 |
| Sliding window, last six examples per cue | 0.07885 | 0.03537 |
| Phase-aware fit | approximately 1.6e-15 | approximately 9.1e-16 |

The phase oracle fits to numerical precision after three identifying demonstrations. A forgetting control improves over retaining all old data, so the generator exposes adaptation to changed mappings. However, this is a forgetting contrast, not evidence that the task specifically requires adaptive geometry. The controls are not state/compute matched to Nagare and no further regression optimization was performed.

## Direct memory change versus addressing change

For a fixed drive and activity, the finite-change identity is:

    r(S+ΔS)-r(S) = ΔS q(S) + S Δq + ΔS Δq.

The first-order addressing term is S Dq[ΔS]. The omitted cross term is second order only as ΔS becomes small; it cannot be silently dropped for a finite write or a full round of writes.

An independent replay recorded **2,400 actual single-token writes** in phase 2, pooling five fixed probe queries. Mean Euclidean norms across those writes were:

| Contribution | Mean norm |
|---|---:|
| Direct memory term | 0.61906 |
| Finite addressing term | 0.15598 |
| Cross term | 0.04391 |
| First-order approximation remainder | 0.04451 |

Thus the query-side pathway is numerically active. These are retrieval-vector norms, not task-loss improvements or an attribution of scalar accuracy. Exact reconstruction residuals were below 1e-5; round-level float32 residuals were around 1e-7. Separate float64 tests agree with autograd JVP and central differences, and first-order remainders decrease quadratically as the update shrinks.

Holding query-side S at its pre-round value while allowing value-side S to update increases mean phase-2 MSE from 0.24275 to about 0.24405, a local addressing-channel effect of +0.00130. This small local benefit does not produce an advantage over G0/G2. A separate **240-row genuine no-write trajectory replay** gives 0.24225 versus intact 0.24275, so even the complete round update does not uniformly improve immediate probes on average.

The original round-level `no_write_mse` field holds the pre-round store but post-round activity, making it a channel hybrid, not a full no-write trajectory. The auditor explicitly supplies the true counterfactual in `independent_audit.json`; this distinction prevents confusing a path intervention with an unmodified recurrent trajectory.

## Validation corrections and provenance

The first pilot's frozen-query control incorrectly used zero feedback before the snapshot, the fresh-regime generator consumed a different random stream for later cue/input draws, and its clamp pooled one operation against a five-operation acquisition score. Those evaluation-control defects were corrected, with the pilot source and artifacts preserved. The final result uses only `validated/` for these measurements.

No training policy used G4 or the fresh regime. The auditor checks representative old/new training episodes and bitwise step equality for all four training-used policies; code inspection confines the changes to evaluation-only branches. Saved weights were reused, with no extra optimizer updates or outcome-driven tuning. The pilot and validated source hashes intentionally differ; the frozen original specification and training provenance remain available in the pilot summary and `pilot_sources/`.

Eight isolated numerical tests pass: restored/stable generator mappings, cross-regime pairing, gamma-zero output/gradient parity, pre-snapshot G4 equivalence, exact decomposition/JVP/remainder, read immutability, feedback norm matching and state counts (checks are grouped within tests). The independent auditor reconstructed all summary aggregates from 27,000 rows, verified first-phase G3/G4 equality across all episodes/regimes, checked source hashes, replayed actual writes and checked frozen slow weights.

The full pilot took 191.37 seconds; corrected evaluation of saved weights took 71.36 seconds. NumPy 2.2.6 and PyTorch 2.15.0+cpu, one CPU thread. Wall times are descriptive and may be affected by the other agent's concurrent tests.

| Frozen artifact | SHA256 |
|---|---|
| Pre-run specification | `6a68b7f84f1d11eab5bb5194adcf16ccd94a62b9da518b4a7b615064454be0c5` |
| Existing core used | `cd8b0326cda29edc90828667a6751b28ce6d4357906281c968ceba7e8aa86a03` |
| Validated experimental subclass | `d8c6ea43e4181c348a7f334cedefef84376458db84913bef8b516d5804298a69` |
| Validated trainer/evaluator | `be2ea931a3bc6809ccb257785b651e3513c2a391c6f87476dced6e63d67b4b77` |
| Validated generator | `ca33b08d2b8f587626bd778451a6eabf4cb06d2667586d2aef64e133c1322b9e` |

## State and fairness limits

Logically required persistent state per sequence is 1,280 reals for G0/G1/G3/G5, 2,432 for G2 and 2,304 for G4. G2 includes Q and a previous raw drive; G4 includes the snapshot. At float32 these are 5,120, 9,728 and 9,216 bytes. Counters exclude fixed graph/parameters and temporary diagnostic clones; the runner may retain convenience references not needed by an optimized implementation.

The shared experiment allocates 25,124 slow parameters, including masked inactive W entries, unused token embeddings and the query map used only by G1. Counting active masked recurrence and excluding unused embeddings/query-map parameters gives 6,692 active slow parameters for G0/G2/G3, and 8,740 for G1. The continuous adapter and readout are included. G3 adds a sparse feedback read but no additional slow query weights or persistent query store.

These are not independently trained architectures. Each policy receives only 75 of the 300 optimizer updates in a shared-model mixture. G3's gamma=1 is outside its trained coupling range; gamma=0.1 is also an untrained setting. G4/G5 are intervention controls. No general efficiency or architecture ranking follows from their endpoint order.

## Decision and research checkpoint

| Question | Scoped status |
|---|---|
| Does the experimental step preserve the existing zero-coupling law? | **SUPPORTED** by fresh checkpoint and gradient parity |
| Do fast writes causally matter on the new task? | **SUPPORTED** by the no-write comparison |
| Does shared S actually alter addressing? | **SUPPORTED** by exact decomposition and single-write replay |
| Does recursive feedback improve acquisition at the declared setting? | **NOT SUPPORTED**; benefit gate failed on all three G0 comparisons |
| Does the medium discover reusable primitives or autonomous organization? | **INCONCLUSIVE / unestablished** |

No existing Nagare arm was replaced. Do not increase gamma or add precision/structural mechanisms on the strength of these results. The next discriminating experiment is a separately trained, equal-exposure G0 versus G3 comparison that first reaches a defensible application-fit threshold, with write-address anchoring versus fully recursive write addresses as a controlled factor. That can distinguish insufficient training, moving-address interference and genuinely unhelpful feedback. Keep the same generator, held-out episodes and causal decomposition; set any expanded budget and fit threshold on new development data before a fresh evaluation. If fixed-query controls continue to match the adaptive arm, report that result rather than adding architectural complexity.

[Self-referential weight matrices](https://proceedings.mlr.press/v162/irie22b.html) already adapt queries, keys, values and update patterns through self-modification. This run establishes no novelty priority for recursive addressing. The proposed stronger contribution—useful, causally demonstrated shared computational reorganization—remains the question, not the conclusion.
