# Resource-Bounded Program Synthesis with Endogenous Decomposition, Composable Certificates and Learned Metareasoning

**Revision 10** of the Unified Computational Architecture (UCA) specification. **Status:** draft, 2026-12-09; amendment 1 (A1–A8, Section 0.1) same day. **Supersedes** revision 9, which is archived with revisions 4–8 and the LDGN and MTN lines. **Rule of change:** any section may be rewritten when experimental evidence contradicts it. Preregistered thresholds change only through a new preregistration; the integrity properties of Section 8 do not change.

Standard terminology throughout. Appendix A maps names used in revisions 4–8.

## 0. Changes from revision 9

Every change below is caused by a specific result (Section 9).

| # | Change | Caused by |
|---|---|---|
| C1 | Factorization is the default composite decomposition step; the forward-table join is optional and off by default | R8b: factorization 0.94–0.95 non-chain coverage vs bidirectional 0.83–0.87, fewer checks, every seed |
| C2 | The default search contains **no learned component** (confirmed by the 10.1 replay): exact decomposition with heuristic ordering. A learned component is admitted only by beating the heuristic on the *same* search (Section 2.4) | R8b: learned ordering 0.96–1.03× the checks of heuristic ordering on the same search, and slower |
| C3 | The learned model's next role is a remaining-cost or lower-bound estimate that feeds stopping, not candidate ordering | C2, plus Section 2.4's need for bounds |
| C4 | Verifiers are components with their own qualification: exact arithmetic only, mutation-tested, extreme-value tested (Sections 4, 8, 13) | R8b-INT: a float-coercion bug in the verifier rejected exactly correct answers |
| C5 | Experiments persist one row per task, compute gates in a separate analysis step from those rows, implement the preregistered acceptance definition in tested code, log peak memory and resume after interruption (Section 7) | R8b: rows not kept, op-budget acceptance not enforced, replay killed by memory pressure |
| C6 | Every learned arm is paired with a gating heuristic arm on the same search (matched baseline) | R8b: the registered heuristic ran on a different search than the winning learned arm |
| C7 | Section 13 (test architecture) is new; the test suite is organized by specification section, not by revision | consolidation of rev4–rev9 suites |

### 0.1 Amendment 1 (external review, 2026-12-09)

No new mechanism. Each item corrects a soundness gap or an accounting ambiguity in the text above.

| # | Amendment | Section |
|---|---|---|
| A1 | Three classes of cost estimate, each with its permitted use. Only a proven lower bound may prune or terminate. Revision 10 as first written proposed a learned bound for dominance pruning, which is unsound: an overestimate prunes the optimum | 2.4 |
| A2 | Structural bounds are conditional on the search state, $\underline L(f\mid M,\mathcal L,\mathcal A)$. The degree bound is corrected to depend on the highest degree already available and on the cost model: $d-1$ under tree cost, $\lceil\log_2 d\rceil$ multiplications under straight-line cost (the second form added after phase 10.2). Adding a library procedure or a primitive must not silently invalidate pruning | 2.4 |
| A3 | Accounting identity: every operation is charged exactly once, even when it serves both search and execution. With $\lambda\ne1$ the objective is a weighted preference, not a literal total | 2.2 |
| A4 | Two objectives are benchmarked separately: cost to the first valid derivation, and total cost (search plus execution) of an economical derivation | 2.2, 2.4 |
| A5 | The stopping incumbent is $U_{\mathrm{public}}$, certified against the public specification only. Protected acceptance (for R8b, the generator's op count) never enters online search or stopping | 2.4, 4, 8 |
| A6 | Deterministic additive decomposition is tried before any learned proposer | 2.5 |
| A7 | Five test requirements: differential, exhaustive optimality, accounting conservation, bound admissibility and metamorphic | 13 |
| A8 | Open work becomes a phased roadmap, 10.1–10.9, with exit criteria | 12 |

## 1. Problem statement

A task $\tau$ supplies inputs, a public specification $\varphi_\tau$ (what must hold of the output), an accuracy requirement $\epsilon_\tau$ and a resource budget $B_\tau$. The system must produce a program (a derivation) $x$ whose output satisfies $\varphi_\tau$, with a certificate that it does, while spending as little as possible on execution, on finding $x$, and over many tasks on building and maintaining reusable components.

The question: **how should a system allocate computation between deriving, searching, learning and reusing, when the cost of deciding is itself part of the cost?**

## 2. Formulation

### 2.1 Lifecycle (outer) problem

Let $\theta_n\in\Theta$ be the reusable state before task $n$: learned parameters, the procedure library and representation choices. An adaptation policy $\sigma$ updates it only between tasks, $\theta_{n+1}=\sigma(\theta_n,\mathcal H_n)$:

$$\min_{\sigma}\ \mathbb E_\sigma\Big[\sum_{n\ge 0}\gamma^n\big(J_{\tau_n}(\theta_n)+C_{\mathrm{adapt}}(\theta_n,\theta_{n+1})+C_{\mathrm{maint}}(\theta_n)\big)\Big].$$

Savings from reuse appear only through lower $J_\tau$; there is no separate savings term. A temporary cost increase to acquire a capability is allowed when it lowers the discounted total. Offline training cost (for example R8b's ranker data collection, $2.7\times10^6$–$3.6\times10^7$ checks per seed) belongs in $C_{\mathrm{adapt}}$ and is always reported.

### 2.2 Task (inner) problem: resource-bounded search

With $\theta$ frozen, a search policy $\pi$ produces a history $H_\tau=(a_0,o_0,\dots,a_T,o_T)$ ending in a derivation $x$ over a decomposition $G$:

$$J_\tau(\theta)=\inf_{\pi\in\Pi}\ \mathbb E_\pi\big[C_{\mathrm{exec}}(x,G)+\lambda\,C_{\mathrm{search}}(H_\tau)\big]$$
$$\text{s.t.}\quad \mathrm{Accept}_\tau(x)=1,\quad \mathrm{Verify}(x,G)=\mathrm{pass},\quad \mathcal E(x,G)\preceq\epsilon_\tau,\quad R(H_\tau,x)\preceq B_\tau .$$

- $C_{\mathrm{search}}$ depends on the whole history, including failed proposals, generation, ranking, verification and stopping decisions.
- $R$ is a resource vector: checks, CPU time, wall time, peak memory, solver calls. Components aggregate differently (peak memory is a maximum). A candidate cap alone is not a resource budget.
- $\mathrm{Accept}$ (task solved) and $\mathrm{Verify}$ (each step valid) are distinct.
- When search may fail, either constrain $\Pr[\mathrm{Accept}=1]\ge1-\delta_\tau$ or define an explicit failure outcome with its cost. In all current benchmarks a budget hit is a failure, recorded separately from other failures.
- **Accounting identity (A3).** $C_{\mathrm{total}}=C_{\mathrm{search\,only}}+C_{\mathrm{exec\,only}}+C_{\mathrm{shared}}$. Every operation actually performed is charged once. A result computed during search and reused in execution is shared, not counted twice. Checks and operations are different units, and $\lambda$ converts between them. For $\lambda\ne1$ in a common unit, $J$ is a weighted preference, not total expenditure; reports give both terms unweighted.
- **Two objectives (A4).** (i) Cost to the first valid derivation: checks, wall time and coverage. (ii) Total cost: $C_{\mathrm{search}}$ plus $C_{\mathrm{exec}}$ of the returned derivation, against a known optimum where one exists (Section 12, phase 10.2). A solver can win (i) and lose (ii). Both are reported; neither replaces the other.
- **Required logging (C5):** per task, checks, wall time, peak resident memory, solver calls, outcome (accepted / rejected / budget hit), and the derivation.

### 2.3 Endogenous decomposition (AND-OR search)

A decomposition step replaces a goal $\varphi$ by subgoals and a reconstruction function:

$$\varphi\ \longrightarrow\ \big(\{\varphi_1,\dots,\varphi_k\},\ \psi\big)\quad\text{with}\quad\Big(\textstyle\bigwedge_i \varphi_i(y_i)\Big)\Rightarrow\varphi\big(\psi(y_1,\dots,y_k)\big).$$

| Step | Subgoals | Reconstruction | Domain condition | Status |
|---|---|---|---|---|
| Additive inverse | $\varphi-x$ | $y+x$ | always | default |
| Subtractive inverses | $\varphi+x$, $x-\varphi$ | $y-x$, $x-y$ | always | default |
| Exact division | $\varphi/x$ | $y\cdot x$ | $x$ divides $\varphi$ exactly | default |
| Factorization | $A$, $B$, $\varphi=A\cdot B$ | $y_1\cdot y_2$ | integer factorization exists | **default (C1)** |
| Library procedure | procedure inputs | procedure | procedure contract (Section 5) | default when the library is non-empty |
| Forward join | none | lookup | value already reachable | optional (C1) |
| Additive splitting $\varphi=A+B$ | $A$, $B$ | $y_1+y_2$ | a chosen partition of terms | open: deterministic proposers first (Section 2.5) |

Every step's reconstruction is checked by a property test (Section 13, layer P).

The cost of a goal satisfies $V(\varphi)=\min_a\big[c(a)+V_{\mathrm{joint}}(\{\varphi^a_i\})\big]$ with $V_{\mathrm{joint}}\neq\sum_iV(\varphi_i)$ in general. Decomposition steps are construction operators and carry no optimality guarantee.

**Measured standing (R8b, 4 inputs, add/sub/mul).** Backward chaining alone: chains 100%, non-chain 76%. With factorization: non-chain 94–95%. Remaining failures sit in balanced depth-3 trees, the case where an additive split is needed and no default step provides one.

### 2.4 Metareasoning: when to search further

With $U(s)=U_{\mathrm{public}}(s)$, the execution cost of the best derivation so far certified against the **public** specification (A5), the optimal stopping recursion is
$$V(s)=\min\Big\{U(s),\ \min_{j\in\mathcal J(s)}\big[\lambda\,d_j(s)+\mathbb E[V(s'_j)\mid s,j]\big]\Big\}.$$

**Dominance pruning (sound).** With valid lower bounds $\underline d_j,\underline L_j$, exploring $j$ cannot strictly improve the total if $U(s)\le\lambda\underline d_j+\underline L_j$. Stopping is justified when this holds for every remaining option and every combination of options.

**No ordering optimality claim.** Cheapest-first is not optimal in general. Generators (1, 100), (5, 90), (10, 1) cost 17 in order and 11 directly (permanent test).

**Termination (current implementation).** Search ends at an external check cap and an iterative-deepening depth bound and returns the first accepted derivation. It measures objective (i) only (A4). Dominance-terminated search is open (Section 12).

**Admission rule for learned components (C2, C6).** A learned component $\ell$ acting on search $S$ is admitted only if, on held-out tasks,
$$\mathrm{cov}(S{+}\ell)\ge\mathrm{cov}(S{+}h)\quad\text{and}\quad J(S{+}\ell)+c_{\mathrm{infer}}\le(1-\delta)\,J(S{+}h),$$
where $h$ is the best fixed heuristic on the **same** search $S$, and $\delta$ is preregistered. Offline training cost is reported in $C_{\mathrm{adapt}}$. At dispatch time the rule uses bounds: never invoke when $J_{\mathrm{default}}-\underline J_{\mathrm{guided}}\le c_{\mathrm{infer}}$; invoke with certainty when $J_{\mathrm{default}}-\overline J_{\mathrm{guided}}>c_{\mathrm{infer}}$; otherwise the call is a reported bet.

**Cost estimates (A1).** Three classes, each with its permitted use:

| Class | Guarantee | Permitted use |
|---|---|---|
| Proven lower bound $\underline L$ | $\underline L(s)\le V^\star(s)$ by proof, under stated assumptions | sound pruning and termination |
| Statistical lower bound | $\Pr[\underline L(s)>V^\star(s)]\le\alpha$ | pruning only under a declared risk budget; reported as risked |
| Unconstrained estimate $\widehat V_\theta$ | none | ordering and expected-value decisions; never pruning |

A learned model may propose a bound or a relaxation. The proposal becomes a proven bound only after an independent check. The rule is unchanged: learning proposes, mathematics validates.

**Structural bounds are state-conditional (A2).** $\underline L(f\mid M,\mathcal L,\mathcal A)$, where $M$ is the set of available values, $\mathcal L$ the library and $\mathcal A$ the permitted operations. A bound also depends on the **cost model**:
- *Tree cost* (no sharing; the implemented metric, `n_ops`): a tree with $n$ binary operations has $n+1$ leaves, so a goal of total degree $d$ needs $V^\star\ge d-1$ operations. Available values of degree up to $m$ count as leaves of degree $m$, giving $V^\star\ge\lceil d/m\rceil-1$.
- *Straight-line cost* (shared subexpressions): each multiplication at most doubles the maximum degree, so at least $\lceil\log_2(d/m)\rceil$ multiplications are needed.

Amendment 1 first stated only the straight-line bound. Under the implemented tree metric it is valid but far weaker: for $x^{16}$ it gives 4, while the true tree optimum is 15. The phase 10.2 reference solver exposed this. A library procedure that raises degree faster than these assumptions allow must declare its own degree gain, or the bound is disabled while that procedure is loaded. Both bounds are admissibility-tested against exhaustive optima (Section 13; `tests/contracts/verification/test_reference_solver.py`).

**Learning's role (C3, revised by A1).** A learned remaining-cost estimate is admitted, by the matched-heuristic rule, for ordering and for expected-value stopping. Pruning remains reserved for proven bounds. The matched heuristic is the structural bound above.

**Joint cost.** A per-subgoal estimator models independent cost and overstates $V_{\mathrm{joint}}$ under sharing. The default search shares only through the per-search failure memo keyed by (goal, depth).

### 2.5 Additive decomposition (A6)

For $P=\sum_{\alpha\in A}c_\alpha x^\alpha$ with $m=|A|$ terms, a term partition $A=A_1\sqcup A_2$ gives $P=P_{A_1}+P_{A_2}$. The selection problem is $\min_{A_1\sqcup A_2=A}V_{\mathrm{joint}}(P_{A_1},P_{A_2})$. There are $2^{m-1}-1$ unordered nonempty bipartitions, so exhaustive choice is infeasible beyond small $m$.

Term partitions do not cover every additive decomposition. Splits that introduce cancelling terms, as in $P=(P+Q)-Q$, lie outside them. That class is recorded as a known gap.

Candidates are tried in this order, each needing a layer-P property before it enters search:
1. **Common-factor grouping:** group terms by a shared nontrivial factor, using a GCD over term subsets, so that each part factors.
2. **Variable-interaction components:** split by connected components of the graph whose vertices are variables and whose edges join variables co-occurring in a monomial.
3. **Horner-style extraction:** $P=x\cdot Q+R$ for a chosen variable $x$.
4. **Bounded partition enumeration:** for $m\le m_0$, preregistered.

A learned proposer is considered only if the best of these leaves a measured gap on balanced depth-3 trees, and it is admitted only under the matched-heuristic rule.

## 3. Certificates

Every value carries evidence $e\in\mathcal K$, and each operation has a sound transformer $\Phi_a:\mathcal K^{k_a}\to\mathcal K$ propagated along the derivation DAG.

| Evidence domain | Certificate | Example transformer |
|---|---|---|
| Exact | identity proof (polynomial identity) | exact ∘ exact → exact |
| Numerical | error bound | $E'\preceq\Phi_a(E)+\epsilon_a$; may amplify; cross terms for products |
| Interval | enclosure | interval arithmetic |
| Probabilistic | distance bound | total variation; reweighting bound $g_{\max}/\mu(g)$ |
| Conditional | assumptions → guarantee | union of assumptions |
| Statistical | confidence | union bound, or downgrade |
| None | unknown | absorbing |

Requirements: soundness; monotonicity where defined; no subadditivity assumption; shared dependencies composed explicitly; a missing transformer yields *unknown*; certificates never upgrade through reuse.

## 4. Verification and non-interference

- $\mathrm{Verify}(x,G)$ checks each step (types, contracts, certificate transformers) and may read the public specification.
- $\mathrm{Accept}_\tau(x)$ decides task success and may consult a protected oracle. Its result is never visible to online search, ordering or stopping. These use only $U_{\mathrm{public}}$ (A5). In R8b, the op budget (the generator's operation count) is protected and is applied only in offline analysis.

**Non-interference.** For $s\equiv_L s'$, states agreeing on inputs, public specification, library and learned parameters but differing in protected data, verifier outputs and search behaviour must agree on four channels:
1. verifier outputs and the action/outcome trace;
2. cache contents and hit sequence;
3. candidate metadata;
4. resource and timing observations, compared as distributions.

The harness that tests this (`uca/lab/noninterference.py`) must detect a deliberately leaky search as a **positive control**. A harness that cannot detect a known leak certifies nothing.

**Status (built).** The harness runs the default search under two oracles. The honest search is clean on all four channels. Three leaky variants are each flagged on their own channel: oracle-guided ordering on metadata, an oracle-keyed cache entry on cache, and an oracle-dependent delay on timing (`tests/contracts/verification/test_noninterference.py`).

**Verifier qualification (C4).** A verifier is a component and is qualified like one:
- **exactness:** exact integer or rational arithmetic only. Floating point is allowed only inside an interval verifier with outward rounding;
- **mutation sensitivity:** single-node mutations of an accepted derivation that change its meaning must be rejected;
- **extreme values:** correct derivations are accepted at inputs up to $\pm10^{12}$ and at powers that cross $2^{63}$ and $2^{64}$;
- **independence:** the verifier shares no code path with the search that produced the candidate, other than the expression type.

Learning signals obey non-interference: acceptance results from completed training tasks may train models; results from evaluation tasks may not.

## 5. Reusable procedures

Pipeline: extraction from an accepted derivation → generalization to typed parameters → contract → qualification by a sound rule (exact identity for exact procedures; statistics alone cannot qualify an exact procedure; a cache is not a procedure) → measured cost-benefit → probation → promotion or retirement. Procedures are tested on unseen inputs. A procedure with an exact inverse contributes a decomposition step.

## 6. Components

| Component | Classical name | Code | Status |
|---|---|---|---|
| Inverse steps | backward chaining / goal regression | `synth.Constructor` | default |
| Factorization subgoals | AND-node decomposition | `synth.Constructor('C')` | **default** |
| Heuristic candidate ordering | fixed best-first heuristic | `order='heuristic'` | **default** |
| Iterative deepening, ancestor cycle check, failure memo | IDA*-style AND-OR search | `Constructor.run` | default |
| Forward table join | bidirectional search | `synth.Constructor('D')` | optional |
| Bottom-up enumeration with value dedup | enumerative synthesis | `synth.forward_search` | baseline only |
| Learned candidate ordering | learned heuristic | `synth.Ranker` | **not admitted** (C2) |
| Learned remaining-cost estimate | learned value / bound | — | phase 10.8; ordering and expected-value use only (A1) |
| Structural lower bound | admissible heuristic | — | phase 10.3 |
| Exhaustive reference solver | ground-truth optimum on small domains | — | phase 10.2 |
| Exact verifier | independent checker | `synth.verify` | default, qualified per Section 4 |
| Typed blocks, overlays, atomic publish | optimistic concurrency control | `core.py` | default |
| Budget reservations and settlement | resource accounting | `runtime.py` | default |
| Procedure library | — | `library.py` | default |

## 7. Experimental protocol

1. **Splits.** Training, validation (all model and hyperparameter selection) and a sealed test used once per preregistration.
2. **Preregistration.** It is written before the sealed run and contains:
   - thresholds;
   - arms;
   - seeds;
   - the acceptance definition **as the name of a tested function**;
   - the gate definitions **as the name of a tested analysis function**;
   - a hash of the code files the run uses.
3. **Metric.** The primary metric is single-attempt success. Multi-attempt success is reported separately.
4. **Baselines.** Mandatory:
   - uniform random;
   - untrained;
   - the strongest non-learned method;
   - **for every learned arm, the best fixed heuristic on the same search** (C6);
   - learned alternatives with matched information and tuning budget;
   - an oracle upper bound where one exists.
5. **Rows (C5).** The runner writes one JSON line per (seed, arm, task) as it goes. It resumes by skipping completed keys, and records the fields of Section 2.2. Summaries are never the only record.
6. **Analysis (C5).** Gates are computed from rows by a separate, tested function. An analysis bug can then be fixed without rerunning the search; the fix and its effect are reported.
7. **Memory (C5).** Each run declares a memory ceiling. The runner checks resident memory between tasks and stops cleanly, resumable, before the ceiling.
8. **Credit.** Learned components are credited only over the matched heuristic, with inference cost included. Offline training cost is reported.
9. **Attribution.** Each claim states how much comes from the specification, the decomposition steps, the ordering, the learned model and the library.
10. **Deviations.** Anything changed after registration is listed, along with the data it was tested on.

## 8. Integrity properties (fixed)

- Typed semantics are independent of learned preferences.
- Protection, verification and budgets are enforced by the runtime.
- Rejected attempts are charged.
- Unresolved subgoals cannot stand in for values.
- Terminal claims match their certificates.
- Non-interference holds on the four channels of Section 4.
- Publication is atomic with version-validated reads; creating a new block conflicts on absence (version 0).
- **Verifiers use exact arithmetic or outward-rounded intervals (C4).**
- **Only proven lower bounds prune or terminate search (A1).**
- **Every operation is charged exactly once (A3).**

## 9. Evidence ledger

| Claim | Result | Source |
|---|---|---|
| Runtime contracts are implementable | 3,600+ tests pass; 0 integrity failures in a 20k-episode fuzz; 0 protection violations under adversarial parameters | rev4–rev8 suites |
| Concurrency bug found and fixed | two creators of one new block both published; fixed by version-0 conflict | rev6 |
| Certified solve→decision chain with iterative refinement | contraction $\rho<1$ certificate; bound $\lVert b-A\hat x\rVert/m$ | rev5 |
| Procedures generalize; caches rejected | 9/9 operation pairs correct on 1,000 unseen inputs | rev6 |
| A library pays for itself in search | 2.3–4.7× success per charged unit, qualification included | rev6 |
| Goal-aware step verification hides where competence comes from | uniform 93/200 vs learned 72/200 | rev4 |
| Consistent labels are necessary, not sufficient | in-distribution 0.75 → 1.0; MLP and GRU still memorize | rev7 |
| Relational encoding generalizes compositionally (route supplied) | held-out 0.69–0.87 vs GRU 0.03–0.08 | rev7 sealed |
| Distributed decision-making adds nothing at small scale | central ties or wins (0.81–0.87) | rev7 sealed |
| Learned whole-derivation construction fails | 0.33–0.43; 0.35–0.47× search speed | rev8 sealed |
| Backward chaining completes chains | coverage 1.0 on fresh chains, 3/3 seeds | R8b sealed (R8b-Q pass) |
| Factorization extends coverage | non-chain 0.94–0.95 vs 0.76 backward-only; enumeration 0.46–0.54 overall | R8b sealed (R8b-MATH pass) |
| Bidirectional join is the stronger decomposition | **refuted**: 0.83–0.87 non-chain, more checks, every seed | R8b sealed |
| Learned ordering beats registered baselines | 0.66–0.74× checks of factorization; 0.43–0.60× of bidirectional heuristic | R8b sealed (R8b-LEARN, R8b-ECON pass) |
| Learned ordering beats a matched heuristic | **no**: 0.96–1.03× checks, slower wall time | R8b sealed, non-gating arm → C2 |
| Integrity (R8b-INT) | **failed as registered**, seeds 31–32; cause: verifier float coercion in $[2^{63},2^{64})$; all rejected constructions were exact identities. Fixed; regression-tested | R8b → C4 |
| Op-budget acceptance and corrected verifier counts | **replayed** (phase 10.1, 8,400 rows, code hash `37a11385…`): 0 verifier failures in any arm, so INT passes. Under the registered op budget, LEARN **fails** on seed 31: learned ordering returned 18 over-budget derivations, giving coverage 0.888 vs factorization 0.924. Q, MATH and ECON pass | `results/r8b_replay.json`; `docs/current/UCA-R8b-Replay-Report.md` |
| Generator op count is a loose proxy for optimal cost | the true tree optimum is below the generator's count on 24% of chains, 44% of irregular, 53% of shared and 62% of balanced depth-3 tasks | phase 10.2, `results/r8b_optimality.json` (descriptive) |
| Returned derivations are near-optimal | solved held-out tasks are optimal 91–100% of the time, mean excess 0.00–0.17 ops; forward enumeration is always optimal (sanity check); learned ordering on seed 31 is the worst case (0.91, +0.17) | phase 10.2 (descriptive) |
| Learned ordering vs matched heuristic, budget enforced | **fails on all 3 seeds**: coverage 0.888–0.924 vs 0.924–0.936; checks 0.96–1.03× | replay → confirms C2 |

## 10. Research questions

1. **Joint decomposition and representation.** Does choosing subproblems and representations jointly reduce cost compared with choosing them independently? *Status: factorization is the first representation-changing step to show a gain (C1); additive splitting is the next open step.*
2. **Transferable metareasoning.** Does a learned estimate of remaining cost transfer across domains and decomposition shapes, and pay for itself against a matched heuristic? *Status: learned ordering did not (C2); learned bounds for stopping are untested (C3).*
3. **Certificate-preserving synthesis.** Can the system discover, compose and retain procedures with sound guarantees while lowering lifecycle cost? *Status: procedures qualify and pay in rev6's setting; not yet connected to the rev10 search.*

Each question is falsified by its own measurement.

## 11. Relation to existing fields

Bilevel optimization; optimal stopping; rational metareasoning; enumerative and deductive program synthesis; AND-OR search; IDA*; equality saturation; abstract interpretation; proof-carrying code; algorithm selection; continual learning; information-flow security; mutation testing. Any contribution lies in a measured integration and is claimed only after a literature review.

## 12. Open work, in order (A8)

| Phase | Work | Exit criterion |
|---|---|---|
| 10.1 | ~~R8b replay under the Section 7 runner~~ **done** | INT passes; LEARN fails under the op budget; MATCHED fails (Section 9) |
| 10.2 | ~~Exhaustive small-domain reference solver~~ **done** (`uca/reference.py`: complete table to 5 ops, 376k polynomials; exact split query to 7) | 10 qualification tests: differential vs `synth` and sympy, brute force without dedup, split query vs table, metamorphic, tree-cost degree bound admissible |
| 10.3 | Structural lower bounds (A2) | zero admissibility violations against 10.2's optima |
| 10.4 | Dominance-terminated search | lower total cost (objective ii) at matched coverage |
| 10.5 | Deterministic additive decomposition (Section 2.5) | higher coverage on balanced depth-3 trees |
| 10.6 | Joint decomposition and representation | improvement over independent selection (research question 1) |
| 10.7 | Procedure library connected to the search | positive lifecycle economics, adaptation cost included |
| 10.8 | Learned cost estimation | beats the strongest matched heuristic (A1 limits its use) |
| 10.9 | Cross-domain evaluation | transfer beyond polynomial construction |

Each phase has its own preregistration. Its acceptance and gate functions get layer-L tests before registration. Done: the four-channel non-interference harness with positive controls (Section 4).

Deferred: consumer integration (including BrainOS); distributed decision-making; structural self-modification of the learner; general theorem proving; novelty claims.

## 13. Test architecture (new)

Tests are organized by what they protect, not by the revision that introduced them. Five layers:

| Layer | Folder | Purpose | Runs |
|---|---|---|---|
| **C — contracts** | `tests/contracts/` | One folder per spec section: integrity (Section 8), certificates (Section 3), verification (Section 4), search (Section 2), procedures (Section 5). Deterministic unit tests of stated properties | every change |
| **P — properties** | `tests/properties/` | Randomized soundness via Hypothesis: every decomposition step's reconstruction reproduces its goal; every accepted derivation is an exact identity; the verifier agrees with exact identity on random derivations | every change |
| **V — verifier qualification** | `tests/contracts/verification/` | Mutation sensitivity, extreme values, exactness, positive controls for non-interference (Section 4) | every change |
| **L — lab harness** | `tests/lab/` | The experiment runner and analysis: rows written and resumable; acceptance definition; gate functions on synthetic rows with known answers; memory ceiling respected | every change |
| **X — experiments** | `experiments/` | Preregistered runs only; read their code hash from the preregistration | once per preregistration |

External conformance probes (`conformance/`) stay separate and read-only.

**Rules.**
- A gate function or acceptance function used by a preregistration must have a layer-L test before registration.
- Every new decomposition step needs a layer-P reconstruction property before it enters a search.
- Every verifier needs layer-V tests before its results count.
- Every harness that claims to detect a failure needs a positive control that it detects.
- A bug found in an experiment becomes a regression test in the layer that should have caught it.

**Required additions (A7)**, each landing before the phase that depends on it:
- **Differential:** the verifier and the reference solver are checked against an independent implementation (sympy `expand`, brute-force evaluation).
- **Exhaustive optimality:** on a domain small enough to enumerate, the reference solver's costs are minimal (10.2).
- **Accounting conservation:** charged totals equal the sum of logged operations; nothing is counted twice or dropped (A3).
- **Bound admissibility:** $\underline L\le V^\star$ on every enumerated goal, including with library procedures loaded (A2, 10.3).
- **Metamorphic:** coverage and costs are invariant under input renaming, operand permutation and equivalent representations of the goal.

**Bugs these layers have already caught.** While being written, layer L found that the runner merged a new row into a torn final line, losing both rows; it is fixed. Layer P found that a test, not the code, wrongly required division of the zero polynomial.

---

## Appendix A. Former names

| Revisions 4–8 | Revision 10 |
|---|---|
| UCA-Core / Runtime / Fabric / Development / Lab | certificates and semantics / execution and accounting / learned components / procedure library / experimental protocol |
| Obligation, placeholder | subgoal |
| Obligation contract | subgoal specification with reconstruction |
| Backward obligation construction | backward chaining by exact inverses |
| Fabric, units, F0/F1 | learned model |
| Goal-blind verification | non-interfering step verification |
| Terminal acceptance | acceptance test |
| Dispatch order, selection-overhead gate | admission rule for learned components; metareasoning |
| Qualification classes | certificate (evidence) domains |
| Ratchet | regression guard |
| UCA-Task | endogenous decomposition |
| Ω = (T, H, M, S, R) | search state, learned parameters, values with certificates, library, resource ledger |
