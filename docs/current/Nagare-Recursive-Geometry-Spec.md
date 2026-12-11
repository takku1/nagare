# Recursive geometry in the actual Nagare medium

Date: 2026-12-11. Exploratory development protocol. Existing core, benchmarks, checkpoints and confirmation seeds remain unchanged. A second agent is running Nagare tests; all implementation/output paths here are new and isolated.

## Objective

Implement the three-phase DFA-5 environment, test whether conventional controls discriminate it, then test shared synaptic query feedback in actual N128 Nagare dynamics. Use repository history, not only standalone regression. Research target: experience changes addressing through the same synapses that store content, and those changes improve subsequent acquisition/preservation/composition. A nonzero addressing effect is a mechanism check, not evidence of useful organization.

## Repository evidence to preserve

Save a content-hashed snapshot of selected `nagare/results` JSONL, current theory/report, `brain/SYNTHESIS.md` and `UNDERLYING-ANALYSIS.md`, archived OSC geometry summaries and UCA binding research. Extract counts, relevant scalar results and caveats without treating historical metrics as fresh replications. In particular: key-only versus dyn confound; teacher/recommit assistance; full-state versus operator-localized transplants; stale-content release; frozen-fabric controls; archived OSC causal criterion failure. Read completed N7 rows, do not infer N8 failure from absent results. Snapshot reads may race the other agent's append-only outputs; record complete parsed lines and do not modify files.

## Minimal architecture and arm definitions

Add `rdm/recursive_geometry.py` as an experimental subclass of the actual `Nagare`. Copy its input-keyed sparse step into this isolated subclass to avoid editing `rdm/core.py` while another agent works there. Pin its source hash, test output/gradient parity at gamma zero, and retain inherited now-slot behavior for checkpoint compatibility. RLS, sparse-key and bilinear extensions are deliberately excluded in this first new arm.

Use residual bounded feedback q=d+gamma*tanh(Td), so gamma=0 is EXACTLY the input-keyed reference, unlike tanh(d+gamma Td) which already changes the zero-coupling baseline. Retrieval is S q on existing sparse edges; local writes use the previous query that was actually used, not the previous raw drive. Targets remain the current drive; write/retention rules are unchanged normalized delta with the existing optional dyn gates. Shared feedback has two sparse reads, no new slow query parameters.

G0 external q=d. G1 q=d+gamma*tanh(L_R L_L d), low-rank offline-learned query map. G2 feedback uses a separate plastic edge array Q, updated by the same delta/retention law using previous raw drive; count its state and previous raw drive. G3 uses S itself. G4 uses the phase-1 S snapshot on the query side during later phases, while the value-side S continues adapting. G5 permutes the G3 feedback vector by a fixed cyclic shift, preserving its instantaneous norm but not semantic alignment. Snapshot/scramble are same-checkpoint interventions, not independently optimized architectures; any distribution-shift limit is explicit.

## Two complementary actual-medium measurements

1. Existing N5k N128 development checkpoints, seeds 100–102: read-only paired query-feedback sweep on original held-out composition and reselection generators, gamma {0,0.1,0.25,0.5,1}. No retraining or overwriting. Sample 128 examples/task/checkpoint. Gamma-zero base/subclass logits must agree within 1e-5. Nonzero performance is an out-of-training-distribution mechanism sensitivity result, not a fair trained architectural ranking.

2. Continuous DFA-5 episodes on the same sparse recurrent Nagare law. Disable NOW and symbol recommit to avoid discrete-class cleanup on real-valued targets; no gate teacher. Add a shared continuous input adapter 8→32→128 (tanh between layers); output is the inherited 128→2 readout. Input includes value, stable operation cue and query/value token type; never a phase or sharing label. A demonstration consists of a query token followed by its observed result token, exercising the original transition-memory update. Between demonstrations, previous value→next-query writes also occur, just as ordinary Nagare transition dynamics dictate. Diagnostic queries use cloned states with writes and decay off.

The adapter is a supplied conventional interface, trained offline with all arms; it is not a discovered primitive. Recurrent activity is retained for prediction; composition uses two sequential cloned query steps with the model's predicted intermediate, but operation order is externally prescribed. This is recurrent-content use, not endogenous operator selection.

## Three-phase generator and controls

Five operations A–E on real two-vectors. Partially shared affine matrices plus small operation-specific residual matrices and independent offsets. Phase 1: A/B share one matrix component, C/D another; phase 2: A/C and B/D share; phase 3 restores exact phase-1 maps. E is unchanged. Randomize cue assignments, coefficients and demonstration order per episode. Every changed cue receives examples; no unobserved changes are scored as inferred. Also evaluate stationary and fresh-phase controls, and report their limits.

Train on fresh episodes, no primitive/decomposition labels, only query-output loss. Development seeds 6100–6102, batch 8, 300 fixed Adam steps, lr .003, clip 1. Train a single balanced mixture of G0/G1/G2/G3 with gamma 0 for G0 and .25/.5 for others; all arms share the same trained slow weights. This is a compact mechanism screen, not separately optimized equal-budget architectural competition. Record optimizer exposures by arm; G1's low-rank weights only train on its exposures. No final-outcome tuning. Training episode: two rounds per phase, one example per operation per round. At every round measure five fresh cloned queries and train their outputs; loss never feeds the runtime state directly except through offline parameter optimization.

Evaluation freezes slow weights for the entire episode and verifies their hash. Twenty episodes per seed, four rounds per phase; evaluate before any demonstration and after each round. Compare G0–G5, gamma {.1,.25,.5,1} for G3 and .5 for G1/G2/G4/G5, plus a G0 no-write control. No-write disables decay too. State counters include S, activity, previous key, Q/snapshot, previous raw drive. Report allocated versus active slow parameters.

Conventional generator diagnostics: independent explicit per-operation affine regression with all accumulated examples (stationary/no forgetting) versus a sliding window of last six examples per cue, and a phase-reset oracle affine ceiling that gets the phase flag solely as a diagnostic. Same observations, no primitive structure given. Adaptation of a forgetting control is expected but does not demonstrate adaptive geometry. If both already solve the task or only an oracle solves it, record the benchmark's limited discrimination. Do not optimize another regression architecture.

## Mechanism decomposition and causal controls

For fixed drive/activity, r(S)=S q(S). Exact finite change:

    r(S+delta)-r(S) = delta q(S) + S [q(S+delta)-q(S)]
                          + delta [q(S+delta)-q(S)].

The user's first-order decomposition omits the final cross term and replaces the query difference by its directional derivative. Measure ALL exact terms, plus a central-difference/analytic-JVP check and shrinking-update remainder. The derivative is with activity and raw drive fixed; do not conflate it with the full recurrent trajectory derivative. Sparse A is absorbed into the edge array/read function.

For G3 q=d+gamma*tanh(Sd), Dq[delta]=gamma*(1-tanh(Sd)^2)*(delta d). Compare addressing and direct-memory term norms, relative remainder and exact reconstruction. Clone a real per-example write, hold query-side S at its pre-write value while letting value S change; compare immediate loss and query drift against the intact update and a no-write clone. This removes the addressing channel for one update without changing stored values. G4 holds it fixed for an entire later phase. Feedback scramble is norm-matched only; it does not match full covariance or computational meaning.

Report absolute MSE, target energy, relative RMSE, per-phase acquisition curves, E preservation, stale phase-1 predictions in phase 2, recovery versus stationary/fresh controls, two-step composition, and query drift. Count every failed/nonfinite episode. Aggregation is per episode then seed; do not treat probe tokens as independent replicates.

## Acceptance and stopping conditions

Integrity: gamma-zero core parity (outputs AND gradients), read-only probes, no slow-weight drift at evaluation, finite state, correct generator sharing/restoration, source-hash stability, exact finite-change reconstruction and second-order first-order remainder. Numerical failure is invalid execution, not failed research.

Exploratory benefit criterion fixed before run: G3 at a prespecified .5 coupling lowers phase-2 mean squared error over G0 and G2 by >=10%, without worsening unchanged E MSE by >10%; additionally phase-2 addressing-clamp removal must remove at least half of that observed advantage over G0. Report individual seeds and other gamma values without selecting a new primary gamma after seeing results. A failed benefit criterion rejects only this tested configuration/budget. No universal novelty, spontaneous primitive discovery or autonomous organization claim.

If training underfits, retain the measured failure and offline losses; do not substitute a regression success or secretly expand the budget. Persist the exact next discriminating action, such as separating equal-exposure training from the mixed-policy screen. Existing checkpoints provide an independent real-medium sensitivity measurement even if new-task training fails.

Prior art: [Irie et al., ICML 2022](https://proceedings.mlr.press/v162/irie22b.html) explicitly generates self-modifying query/key/value/update patterns. Recursive addressing is not itself a priority claim. Novelty would need the stronger causal organization results plus comparisons under matched resources.
