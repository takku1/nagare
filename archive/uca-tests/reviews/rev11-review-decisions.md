# Revision 11: external review decisions

Date: 2026-12-09. Spec: `../unified-computational-architecture-rev11.md`. This file records which external review points were adopted into rev11 and which were rejected, with the reason for each. Change IDs refer to the spec's Section 0 table.

## Review 1: refinement concept (sequence-refinement design)

| Point | Decision | Where / why |
|---|---|---|
| Refinement (repair instead of reconstruction) as a capability | adopted, experimental | R1, Section 2.6. Evidence fit: 10.2 showed the remaining gap is coverage, not economy |
| Residual-driven subproblems $P=\widehat P+\mathrm{Solve}(P-\widehat P)$ | adopted | R2. Also covers cancellation, which term partitions cannot |
| Persistent candidate domains | adopted, as a task-local store $\mathcal P$ with charged retention | R3, S8 |
| Dependency-guided block revision / factor graph | adopted in principle; deferred | R4, phase 11.5. The single-output polynomial benchmark has no coupled constraints, so it needs a new benchmark |
| Experiment arms A–F | adopted | Section 12, experiment R11 (phase 11.4), run after the additive-split phase 11.3 |
| Lexicographic descent, normalized beliefs, quadratic residual aggregation, greedy value-of-computation ratio, statistical feasibility in place of certificates, repeated protected acceptance checks, unbounded persistence | rejected | R5, as listed by the review itself |

## Review 2: consolidation proposal ("Building Rev11 Better")

| Point | Decision | Where / why |
|---|---|---|
| One search state $s$ organizing the spec | adopted | S1 |
| One cost functional (ledger, each event charged once) | adopted | S2; A3 holds by construction |
| One admission rule for learned and non-learned components | adopted | S3 |
| One refinement operator | adopted, **corrected** | S4. The review's table was wrong in two rows: residual extension keeps $\widehat x$ (new root $\widehat x+\square$) rather than reopening everything, and the alternatives store is state that Build reads, not a refinement case. Reconstruction is the degenerate case (hole at the root) |
| Library case of the degree bound as "max of declared gains" | **rejected as unsound**; replaced | S5. A declared gain is not a lower bound on cost. The bound uses the most permissive checked gain, and an unchecked procedure disables degree pruning |
| Layer B (bounds) tests | adopted | S6, Section 13 |
| "Preregister layer B" | rejected | Preregistration fixes the gates of scientific claims; a test layer is not a claim |
| State-indexed component table | adopted | S7, Section 6 |
| Merge change tables, merge proposer lists, compress the not-imported table, shrink Appendix A | adopted | Sections 0, 2.5, 2.6 and Appendix A |
| Replace the roadmap with a column of the component table | partly adopted | Section 6 has a status column; Section 12 keeps order and exit criteria, which a column cannot hold |

## Review 3: mathematical tightening

| Point | Decision | Where / why |
|---|---|---|
| Distinct symbols for goal cost and search value | adopted | S9: $W(\varphi\mid s)$ vs $V(s)$ |
| Explicit $W_{\mathrm{joint}}$ through intermediate states | adopted | Section 2.3: a minimum over solving orders, showing why it is at most the sum of the parts |
| $U(s)$ semantics, sunk cost, units in the pruning inequality | adopted | S9: $V$ is cost-to-go, sunk cost excluded, all terms in ledger units, $U$ is the remaining cost of the incumbent |
| Split persistent from per-task state | adopted, **simplified** | S8: $\Sigma=(\mathcal L,\theta)$ and $\sigma=(M,\mathcal D,\mathcal P,\mathcal R)$. No separate persistent store; cross-task reuse goes only through promotion into $\mathcal L$. The code already resets the failure memo per task |
| $\mathrm{Inv}$ as a partial function | adopted | S10 |
| Copy-on-write for shared DAG nodes | adopted | S10. A real gap: a hole under a shared node would have changed its other parents |
| Ring, degree conventions and gain parameter $K$ | adopted | S11 |
| $\epsilon_\tau=0$ in exact domains | adopted | Section 2.2 |
| Certificate domains as preorders | adopted, one sentence | Section 3 |
| Residual extension as a "category mismatch" | rejected | It is not one: $\widehat x+\square$ is a new root with $\widehat x$ as an operand. The text now says so |
| Context-composition algebra | rejected for now | Nothing in the spec or code would use it yet |

## Review 4: check of the review 3 changes

| Point | Decision | Where / why |
|---|---|---|
| Tag the Section 2.1 table rows as persistent $\Sigma$ or per-task $\sigma$ | adopted | Section 2.1 table has a Part column |
| Degree bound when exact division is present | adopted, **reframed** | Section 2.4. Division is a backward search step whose reconstruction is a multiplication, so it never appears in a derivation. One sentence says so, and notes that $\deg(f/g)\le\deg f$ would keep the bound valid if a division primitive were ever added |
| $J$ overloaded at dispatch time | adopted | Section 2.4. $J$ (task-level, over the distribution) decides admission. Mid-search dispatch uses remaining-cost bounds $\widehat W_{\mathrm{default}}(s)$ and $[\underline W_{\mathrm{guided}}(s),\overline W_{\mathrm{guided}}(s)]$ in ledger units |

## Review 5: post-consolidation assessment

| Point | Decision | Where / why |
|---|---|---|
| $W_{\mathrm{joint}}$ order-minimum ill-defined | adopted, **corrected** | S15. The suggested "(a)" had the inequality backwards: separate per-subgoal solving is one joint derivation, so $\sum W$ is an upper bound, not a relaxation. Now defined as a minimum over joint derivations (which fixes order and intermediate states); search reports only upper bounds; the reference solver computes exact values |
| Degree bound ignores procedure cost | adopted as a named limitation | Section 2.4: sound but weak for $c_p>1$; a per-cost bound is a phase 11.1 deliverable |
| Dispatch rule mixes estimate with bound | adopted | S12. Both sure cases now use bounds; estimates only rank bets |
| Non-interference channel 4 overclaims | adopted | S16. Stated as a Mann–Whitney location-shift test (15 reps, α=0.01) with a 4 ms positive control; smaller or shape-only leaks are an explicit assumption |
| Exact vs approximate residuals | adopted | Section 2.6: an inexact step or a bounded requirement makes $\mathrm{Inv}=\bot$ for an exact context |
| $U(s)$ and materialization | adopted | Section 2.4, one sentence |
| Bound-composition algebra | adopted, **narrowed** | S13: max always; sums only over disjoint ledger events; plus a layer-B test. Depth and degree bounds cover the same tree, so they combine by max, as the review said |
| Refinement-completeness conjecture | **rejected as stated**; replaced | Trivially true (root hole and additive residual extension always have a requirement), and its arm predictions do not match R11 (residual extension is arm B). Replaced by a descriptive repairability ceiling measured with R11 |
| "Ledger-martingale" risk | adopted, **renamed** | S14. It is a union bound, valid under adaptivity with conditional $\alpha_e$; no martingale is needed. The test checks the violation rate is at most $\sum\alpha_e$, not equal to it |
| Small items (status words, $G_c$ tense, policy rows, §7 wording, §9 note) | adopted | Sections 2.1, 2.3, 6, 7, 9 |

## Review 6: readiness assessment ("freeze and test")

| Point | Decision | Where / why |
|---|---|---|
| Freeze the architecture; start phase 11.1 only | adopted | No new mechanisms; 11.1 tools built |
| Statistical pruning conflicts with Section 8 | adopted | S17: inactive until a phase preregisters it |
| Retrospective materialization vs search-time charges | adopted | S18: provisional charges during search, settled at termination; decisions use $\kappa_{\min}$ |
| Reference optimum is execution cost only | adopted | S19: $V^\star\le W(G\mid s_0)$ |
| Failed tasks and coverage trades in admission | adopted | S20: failure costs spent ledger plus a preregistered penalty; coverage credited only through it |
| Clamp degree bounds; test from intermediate states | adopted | S20 and layer B (intermediate-state reference with extra leaves) |
| Constants in the bound tests | not applicable | The domain has no constants; zero and negative coefficients are tested instead |
| BrainOS integration | deferred | Out of scope by the user's standing rule (validate UCA on its own) |
