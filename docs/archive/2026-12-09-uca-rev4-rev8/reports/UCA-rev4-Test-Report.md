# UCA rev4 — Test and Qualification Report

**Date:** 2026-12-08 · **Spec:** `unified-computational-architecture-rev4.md` · **Suite:** `uca-tests/`
**Context:** rev4 is the candidate runtime contract under the BrainOS adaptive-substrate pivot (pivot §25).

## Verdict

The rev4 contracts that can be checked are **implementable and hold under test**. These are the Phase 0–1 substrate, the Phase 3 certified-approximation chain, and the runtime and budget invariants. Two items in the spec are wrong or loose (§15 erratum, §9 reweighting constant). The Phase 2 gate ("cost-to-accuracy advantage or negative result with measured attribution") is met in a toy setting. A learned descriptor policy beats fixed and heuristic control overall, but loses on cheap tasks because of its own inference overhead. Nothing here qualifies the BrainOS developmental claims. The coupling probe shows that task success under a goal-aware verifier measures governance rather than learning.

| Suite | Result |
|---|---|
| Spec + BrainOS coupling tests (`tests/`) | **3,357 passed** (5.5 s) |
| Wilderbeast conformance (own venv, Z3 5.5.0) | **16 passed** |
| Chilicrisp conformance (measured runs) | **12 passed**; gating probes stable 3/3 reruns, ratchet 3/3 |

## 1. Spec conformance (reference implementation)

| Area | What was tested | Result |
|---|---|---|
| §5.2 bit filtering | 10k random flag/mask cases vs truth table; unknown ≠ false | Pass |
| §5.3 / §10 transactions | Immutable writes, missing capability, invisible speculation, optimistic conflict, **injected fault mid-publish leaves no partial state** | Pass |
| §5.5 / §10 invalidation | Publish revokes dependent certificates, clears CERTIFIED flag and known bit atomically, bumps versions | Pass |
| §5.4 placeholders | Legal lifecycle only; post-condition cannot be weakened; FAILED blocks dependents transitively, independents continue; alternative binding resumes; slot budget; cycle rejection; reopen needs new version; certified fixed point with cap | Pass |
| §4 measures | Pushforward mass, reweight preconditions, Markov TV non-expansion (200 random kernels) | Pass |
| §15 modular example | P((3X+5) mod 24 = 8) = 1/8 for N up to 8·10⁶ in O(log M) ops; 400 random affine queries equal enumeration; independent O(M) verifier rejects a wrong answer; cross-checked against the repo's `mtn.measures.residue` | Pass |
| §9 error algebra | Lipschitz composition, missing rule → unknown, lossy merges never reset error, merge-radius soundness, matvec bound (500 trials) | Pass |
| §15 certified chain | Exact rational worked example; float chain over 2,000 random SPD systems | **0 wrong certified decisions** |
| §10 reuse economics, §16.4 partition | Break-even formulas; break-even sign invariant under reclassification (2,000 cases) | Pass |
| §7, §10, §12, §14 runtime | 3,000-episode fuzz with lying cost predictions: never over budget, reservations released, debit exactly once, productive + overhead = spent, terminal from protected capacity, `T_max` honoured, terminal claim matches state, CAP_EXCEEDED discards overlay, late rejection doesn't downgrade a qualified result | Pass |

### Spec findings (feed back into rev5)

1. **§15 erratum.** The spec says "a residue modulo 8 alone does not preserve the full distribution of (3X+5) mod 24." That's false: 3X mod 24 = 3·(X mod 8), so the residue mod 8 determines it exactly. The test proves this by pushforward. The caution is real for other coefficients, such as (5X+5) mod 24, so swap in that example.
2. **§9 reweighting constant is 2× loose.** 200k adversarial Dirichlet draws plus 3k exact-rational cases gave 0 violations of gmax/gmin, and the supremum ratio approaches it. The spec's 2·gmax/gmin is valid but conservative. This is empirical, not a proof. Prove gmax/gmin or keep 2× with a note.
3. **§15 chain needs a refinement rule to be useful.** The one-shot bound `(r + e_A‖x̂‖)/m` is dominated by `e_A‖x̂‖` and almost always abstains. I added preconditioned iterative refinement (x̂ += Â⁻¹(b − Ax̂), bounded by ‖b − Ax̂‖/m), which the spec's "refine or abstain" permits:

| truncated tail | δ | refine cap 0 | 1 | 3 | 10 | mean steps @10 |
|---|---|---|---|---|---|---|
| 0.001 | 0.5 | 67% | 100% | 100% | 100% | 0.3 |
| 0.01 | 0.5 | 0.3% | 87% | 100% | 100% | 1.1 |
| 0.05 | 0.5 | 0% | 2% | 57% | 100% | 3.5 |
| 0.1 | 1.0 | 0% | 0% | 32% | 99% | 4.4 |
| 0.2 | 0.5 | 0% | 0% | 0% | 0% | — (Weyl m ≤ 0) |
| 0.2 | 1.0 | 0% | 1% | 51% | 99% | 3.7 |

Certified decisions were never wrong in any cell. The design choice that matters is the shift δ: too small and the Weyl lower bound goes non-positive, so the chain abstains before refining. Recommend that rev5 specify refinement as a declared operation with its own cost and contraction certificate (e_A/λ_min(Â) < 1).

## 2. Experiments (`results/experiments.json`)

**E1 — conversion helps, is neutral, or hurts (§16.3).** Compact modular solve plus independent verify costs about 60–70 ops whatever N is. Enumeration costs N. At N=8 compact is 8× *more* expensive, at N=64 they're even, at N=2·10⁶ it's 33,825× cheaper (wall 6 µs vs 242 ms). The verifier dominates compact cost (56–64 of 62–70 ops).

**E2 — low-rank break-even.** Under a flop model, q* ≈ 9–18·n queries before eigendecomposition pays. Measured at n=256, k=16 in NumPy: q* ≈ 5,900, because per-query dense matvec is only 1.5× slower than factored at this size (call overhead dominates). Model and measurement disagree by about 2.5×, so measure costs rather than trusting the model.

**E5 — Phase 2 controls (§16.1, toy).** Mixed modular and matrix task families, 5 seeds, 2,000 held-out tasks with shifted ranges. Every config is verified exact, so correctness and coverage are matched at 1.0. Regret is total cost vs per-task oracle:

| Config | Regret (mean ± sd) | modular family | matrix family |
|---|---|---|---|
| A fixed enumerate | 141% ± 10 | 105,000% | 136% |
| A fixed compact | 33% ± 2 | 22% | 33% |
| B hand heuristic | 11.5% ± 0.4 | **3.2%** | 11.5% |
| C separate learned policies | 6.9% ± 1.3 | 13.0% | 6.9% |
| **E shared learned policy** | **6.9% ± 1.3** | 13.0% | **6.9%** |

How E got there, as I adjusted it: raw-descriptor classifier 13.5% → cost-weighted 13.2% → cost-ratio descriptors 6.9%. The modular-family gap is **policy inference overhead**, not bad decisions. Ten op-units per decision against roughly 77 units per modular task is the whole 13%, and a tuned threshold on the same feature gets 0.15%. C vs E is a tie here: one shared policy loses nothing to per-family policies, but this toy has no cross-family structure to exploit. The joint-selection hypothesis is therefore neither supported nor refuted. Next step: charge inference in proportion to task scale, or skip the policy when the descriptor alone decides.

**E6 — runtime stress.** 20,000 adversarial episodes: 0 integrity failures, 12,253 CAP_EXCEEDED events handled, outcomes 80% Abstained, 11% Partial, 9% Exact. Overhead share is 90% under random actions, which is expected for a stress test and isn't an efficiency claim.

**E7 — certificate reuse.** Applicability check (version compare) costs about 0.1 µs vs 11 µs–10.7 ms for fresh verification, so reuse breaks even at N=2. That assumes the proof costs one fresh verify, which is optimistic for real proof search.

## 3. Wilderbeast against rev4 (critical read)

| rev4 contract | Wilderbeast behaviour | Assessment |
|---|---|---|
| §10 tri-state verifier | `unsat` = valid, `sat` = counterexample, 1 ms timeout on a nonlinear query → `unknown`, malformed SMT → `error`; parser warnings downgrade to `error` | **Conforms**; unknown never passes as valid |
| §8/§15 representation conversion | 8×8 double prefix sum: dense 56 → inverse recurrence 24 → two-stage factorization 16, Z3 UNSAT for all integers at n=8 | **Conforms.** Independently confirmed: emitted code equals dense action on 200 + 300 random inputs up to 10⁹ |
| False equivalence | Tampered stage → `sat`; 3 non-recurrence matrices (non-Toeplitz, singular, non-integer inverse) → no winner | **No false positives found** |
| §2/§5 identity | Content-addressed store; tampered bytes and dangling dependency rejected; closure verify | **Conforms** |
| §10 hard caps | State and solver caps raise `Exhausted`; in-process wall limit is self-described "cooperative" | **Gap**: native calls are timeout-bounded, but the loop isn't a runtime-enforced cap |
| §16.4 cost accounting | Costs are a declared formula over coefficients, not measured | **Gap.** The formula overcounts first-element ops (claims 16, executes 14), which is conservative |
| "winner" semantics | On the 4×4 triple prefix sum the winner costs 12, equal to the dense baseline; the inverse candidate costs 20 | **Caution**: "winner" means cheapest verified candidate, not an improvement over baseline. Check `winner < baseline` before claiming gain |

**Did it discover anything new?** No. Its rewrites (prefix-sum inversion, polynomial factorization) are textbook, valid only at a fixed dimension, and its own STATUS records zero autonomous discoveries. Its 4 challenge speedups came from hand-written baselines.

## 4. Chilicrisp against rev4 (critical read)

| rev4 contract | Chilicrisp behaviour | Assessment |
|---|---|---|
| §16.3 never credit cheap wrong answers | Wrong output → `broken` even though it's cheaper | **Conforms** |
| §10 unknown doesn't authorise | Relative budget without baseline → `incomplete`, never `fits` | **Conforms** |
| Budget detection | Fat candidate 266 MB vs 64 MB limit → `over_budget`; lean 13 MB → `fits` | **Conforms** |
| Evasion attempts | 400 MB spike freed instantly (413 MB seen), child process (427 MB), short-lived child (413 MB), cache-to-disk cheat (flagged `changed_files`, not `fits`), forbidden import → `broken` | **All caught** |
| Efficiency pressure | Ratchet: after a lean fit, a candidate inside the brief but regressing past the ratchet → `over_budget` (3/3) | **Conforms**: it pushes, not just gates |
| §16.3 paired, repeated runs | 3 alternating-order runs per arm | Conforms (n=3 is thin for timing claims) |
| §12 recovery needs evidence | `rollback()` re-runs correctness and benchmark; failure → `INTERRUPTED`, not partial (source-level check only, not executed) | Conforms by inspection |
| §10 hard caps | Default tier is "none: measured after the fact"; only the timeout is enforced; cgroup tier is opt-in on Linux | **Gap**, honestly labelled |

## 5. BrainOS implications

Pivot §25 keeps rev4's typed blocks, bit descriptors, measures, placeholders, overlays, certificates and library. This suite qualifies everything on that list *except* the procedure library (§11) and learned placement, which aren't implemented here.

**Coupling probe** (`tests/test_brainos_coupling.py`, pivot §7–9): 6 units share random message, update and proposal weights, use softmax routing, and propose integer ops in random order through rev4 overlays.

- **Safety holds.** Across 300 runs (200 neural, 100 uniform) and 71,905 proposals, protected inputs were never altered and no result committed without its verified dependency.

- **Governance is the hidden competence.** Untrained neural units completed the task in 72/200 runs, and a uniform-random proposer with no network did better at 93/200. The verifier checked each write against the goal contract, so success measured the verifier. That's exactly pivot §19's "hidden source of the intelligence" risk.

Required before any BrainOS competence claim:

1. Verifiers must check *validity* (types, semantics, error bounds) but not *goal membership*.
2. Every learning result needs a uniform-random proposer control under the same governance.
3. Selection and inference overhead must be charged at the scale of the task (E5 shows it decides cheap families).

## 6. Limits

- Every experiment is small and synthetic; costs are op-count models except E1/E2/E7 wall times.
- No real BrainOS code was exercised (its suite is 1,239 tests at ~13 min and wasn't run).
- Wilderbeast and chilicrisp were tested only on the surfaces above, and the chilicrisp dev loop and rollback weren't executed end to end.
- The E4 constant is empirical, not proved.

## 7. Next steps

1. Fold the three spec findings into rev5.
2. Re-run the BrainOS coupling probe with a goal-blind verifier and a trained proposer (pivot §22 learnability gate).
3. Add a §11 procedure-library test (consolidation utility with a probation tier).
4. Run C vs E on a task distribution with real cross-family structure.
