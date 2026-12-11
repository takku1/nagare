# DFA-5: changing computational relationships at runtime

Date: 2026-12-11. Follow-up protocol, not executed. Written separately after the DFA-1–4 runs; does not amend their specification or outcomes.

## Actual target

Experience changes relationships between computational capabilities, and those changes improve subsequent acquisition and computation. Frozen slow weights alone are insufficient: fixed-feature RLS already changes its history-dependent update metric. A successful result must distinguish task fitting, covariance adaptation, online representation adaptation, and causal shared-medium reorganization.

## Generator and evidence available to the learner

Use four stable operation cues A–D and multiple continuous inputs. A cue identifies which operation is requested, never a primitive or a sharing relation. Hidden operations contain partially shared transformations plus independent residual components, rather than identical full operations. Include an unrelated operation whose behavior stays fixed. Each phase supplies identifying demonstrations for every changed operation before scoring adaptation; no phase label, decomposition or change flag reaches the learner.

Phase 1: A/B share a component, C/D share another. Phase 2: reassign components so A/C share and B/D share, with matched coefficient magnitude and output energy. Phase 3: restore the exact original mappings. Counterbalance labels and phase order across episodes. Include stationary, fresh-phase, component-independent and fully duplicated controls. A three-phase return can test savings but does not by itself prove recovered organization: compare with equal-extra-exposure and matched-rehearsal controls. Keep changes identifiable and distinguish changed outputs from changed latent decomposition with identical behavior; the latter cannot be inferred from demonstrations alone.

Split episode generators and random seeds into meta-training, localization, development and untouched evaluation sets. Balance primitive occurrence by composition position; include entire held-out structural patterns, not only random pair omissions. Expose enough examples to identify the declared hypothesis class. No exact latent-library recovery claim without additional identifiable assumptions.

## Architecture progression and controls

Start a new N128 development arm, preserve N5k. First measure its existing shared S and query behavior before adding a mechanism. Compare external fixed query, offline-learned query, and runtime-adaptive query at the SAME fast-write rule. Only then compare precision methods. Freeze all slow weights during complete evaluation episodes, including every phase boundary. Record hashes before and after; resetting or gradient-updating slow weights invalidates that episode.

Use a conventional online-feature learner, a fixed-feature RLS learner, an equal-state larger delta/replay learner and an explicit task-memory learner as substantive controls. Match task examples, output labels, episode resets, warmup, replay and phase information. Account for activity, query/plastic state, covariance, controllers, replay buffers, graph metadata and intermediate supervision. Report state/compute tradeoff curves instead of a single unmatched victory. Offline feature learning is an independent baseline, not evidence of runtime development.

A minimal shared-query candidate is q_t=phi_theta(d_t,z_t,(A⊙S_t)d_t): the existing plastic state participates in query construction as well as retrieval. This is a candidate, not a recommendation to merge without measurement. Compare against a separately allocated query trace with equal total state; the latter explicitly partitions function. Runtime query adaptation must be learned from sequential task loss, not from primitive labels, an orthogonality objective or targets for which cues should share.

Before changing architecture, establish that the original task actually separates fixed and adaptive query systems. If ordinary fixed-feature controls solve all phases equally well, strengthen retention/generalization requirements or report that the benchmark does not discriminate; do not credit a more complicated arm merely for surviving it.

## Effective interaction and independent prediction

For a pure delta write with no decay, delta r_b=eta e_a (q_a^T q_b). For the implemented normalized rule divide by 1+||q_a||². For a row-wise RLS write, delta r_i,b=e_i,a q_i,b^T P_i q_i,a/(1+q_i,a^T P_i q_i,a). Include retention terms if present. Coupling sign alone does not determine benefit: task residuals, output projection and nonlinear dynamics also matter.

Measure four distinct objects throughout each episode:

1. Raw query similarity at standardized activity and identical diagnostic inputs.
2. History-dependent preconditioned update coupling.
3. Predicted immediate cross-query output change from the actual update law.
4. Observed signed task-loss change, including a no-write clone and subsequent recovery.

Separate probes from experience; diagnostics must neither write state nor provide training targets. The standalone verifier already checks the delta and RLS cross-query equations against actual writes. In the recurrent medium, compare immediate linear contribution separately from later nonlinear effects. Full Jacobian interactions may be useful but are measurements, not prescribed desired organization.

## Measurements and primary criterion to freeze before implementation

Record absolute MSE, target energy and relative RMSE; acquisition examples to a development-fixed error criterion; retained unrelated-task error; complete directed interference matrices; adaptation/recovery curves; and correctness-conditioned history equivalence. Probe no-write clones and update-scrambled controls to distinguish actual learning effects from dynamics and drift. Include regularization-matched iterative ridge optimization, not only unregularized delta replay. Sweep correlation strength around transitions identified in DFA-1; expand independent seeds there rather than treating factorial cells as replications.

Before evaluation, choose one fixed summary of phase-2 acquisition cost plus unrelated-capability damage and one of phase-3 recovery savings. Set effect thresholds using development data only and save exact code hash/budgets. Require improvement against both fixed-feature RLS and a conventional adaptive-feature control; report all failure tradeoffs and uncertainty across independent episodes/seeds. Leave thresholds unfrozen in this proposal rather than inventing them after inspecting the evaluation data.

## Causal reorganization requirement

Discover masks or subspaces on localization episodes only; freeze all choices before evaluation. Prefer subspace interventions because individual coordinates are basis dependent. Require selective effects across capabilities and recombinations consistent with shared computation, preserved unrelated behavior, and comparison with random/magnitude-matched subspaces, sham, wrong-context, whole-state and rescue interventions.

For a state shared by query and value paths, a physical state transplant changes both. Use explicitly labeled channel interventions: compute queries from phase-1 versus phase-2 cloned state while holding the retrieval store and standardized content fixed, then reverse the intervention. These hybrids can be off-manifold; include interpolation and rescue controls, and do not equate a computational-path intervention with a physically independent module. Activity resets can themselves destroy useful computation; compare matched resets across arms.

Strong support requires: changed experience → changed effective organization → a causal improvement in subsequent learning/computation, beyond conventional controls. A changed similarity heatmap, a changed RLS P matrix, generic feature-lesion damage or fewer errors after more examples is insufficient.

## Resume checkpoint

DFA-1–4 artifacts live under `nagare/standalone/adaptive_geometry/`. The capacity/feature references address necessary controls, not this hypothesis. Next decisive action: implement a versioned three-phase generator and establish a fixed/adaptive conventional-control gap under identifiable partially shared tasks; then instrument a new Nagare arm with the same protocol. No production merge, checkpoint replacement or benchmark-track change is authorized by a favorable standalone reference alone.
