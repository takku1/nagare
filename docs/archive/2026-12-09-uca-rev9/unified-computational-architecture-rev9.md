# Resource-Bounded Program Synthesis with Endogenous Decomposition, Composable Certificates and Learned Metareasoning

**Revision 9** of the Unified Computational Architecture (UCA) specification. **Status:** draft, 2026-12-09. **Supersedes** revisions 4–8 as the normative description; those remain as history. **Rule of change:** any section may be rewritten when experimental evidence contradicts it. Preregistered thresholds change only through a new preregistration; the integrity properties of Section 8 do not change.

This revision drops the project-specific vocabulary of revisions 4–8 ("fabric", "units", "obligations", "UCA-Task", and so on) in favour of standard terms. Appendix A maps old names to new ones.

---

## 1. Problem statement

A task $\tau$ supplies inputs, a public specification $\varphi_\tau$ (what must hold of the output), an accuracy requirement $\epsilon_\tau$ and a resource budget $B_\tau$. The system must produce a program (a derivation) $x$ whose output satisfies $\varphi_\tau$, with a certificate that it does, while spending as little as possible on execution, on finding $x$, and over many tasks on building and maintaining reusable components.

The question this architecture studies is not "which network" but: **how should a system allocate computation between deriving, searching, learning and reusing, when the cost of deciding is itself part of the cost?**

## 2. Formulation

### 2.1 Lifecycle (outer) problem

Let $\theta_n\in\Theta$ be the reusable state before task $n$: learned parameters, the procedure library and representation choices. An adaptation policy $\sigma$ updates it only between tasks, $\theta_{n+1}=\sigma(\theta_n,\mathcal H_n)$, where $\mathcal H_n$ is the execution history so far.

$$\min_{\sigma}\ \mathbb E_\sigma\Big[\sum_{n\ge 0}\gamma^n\big(J_{\tau_n}(\theta_n)+C_{\mathrm{adapt}}(\theta_n,\theta_{n+1})+C_{\mathrm{maint}}(\theta_n)\big)\Big].$$

Savings from reuse appear only through lower $J_\tau$; there is no separate savings term, which would count them twice. A temporary cost increase to acquire a capability is allowed when it lowers the discounted total.

### 2.2 Task (inner) problem: resource-bounded search

With $\theta$ frozen, a search policy $\pi$ produces a history $H_\tau=(a_0,o_0,\dots,a_T,o_T)$ of search actions and their outcomes, ending in a derivation $x$ over a decomposition $G$:

$$J_\tau(\theta)=\inf_{\pi\in\Pi}\ \mathbb E_\pi\big[C_{\mathrm{exec}}(x,G)+\lambda\,C_{\mathrm{search}}(H_\tau)\big]$$

subject to

$$\mathrm{Accept}_\tau(x)=1,\qquad \mathrm{Verify}(x,G)=\mathrm{pass},\qquad \mathcal E(x,G)\preceq\epsilon_\tau,\qquad R(H_\tau,x)\preceq B_\tau .$$

- $C_{\mathrm{search}}$ depends on the whole history, including failed proposals, generation, ranking, verification and stopping decisions. Two searches that end at the same $x$ can cost very different amounts.
- $R$ is a resource vector: operations, CPU time, wall time, peak memory, solver calls and candidates. Its components aggregate differently (peak memory is a maximum, not a sum). A cap on candidate count alone is not a resource budget.
- $\mathrm{Accept}$ (the task is solved) and $\mathrm{Verify}$ (each step is valid) are distinct. A valid, exact derivation can be irrelevant to the task.
- **Logged today (R8b):** checks (candidate evaluations and recursive calls) and wall time per task. Peak memory and solver calls are not logged. No non-additive bound is enforced mid-search; the only enforced limit is the check cap, which ends the search with a recorded failure.
- When search may fail, the formulation either constrains $\Pr[\mathrm{Accept}=1]\ge 1-\delta_\tau$ or defines an explicit failure outcome with its cost.

### 2.3 Endogenous decomposition (AND-OR search)

The decomposition $G$ is constructed during search, not supplied. A decomposition step replaces a goal specification $\varphi$ by subgoals and a reconstruction function:

$$\varphi\ \longrightarrow\ \big(\{\varphi_1,\dots,\varphi_k\},\ \psi\big)\quad\text{such that}\quad\Big(\textstyle\bigwedge_i \varphi_i(y_i)\Big)\Rightarrow\varphi\big(\psi(y_1,\dots,y_k)\big)$$

under stated domain conditions. Sources of decomposition steps:

| Step | Subgoals | Reconstruction | Domain condition |
|---|---|---|---|
| Additive inverse | $\varphi-x$ | $y+x$ | always |
| Subtractive inverses | $\varphi+x$ or $x-\varphi$ | $y-x$ or $x-y$ | always |
| Exact division | $\varphi/x$ | $y\cdot x$ | $x$ divides $\varphi$ exactly |
| Factorization | $A$, $B$ with $\varphi=A\cdot B$ | $y_1\cdot y_2$ | factorization exists over the integers |
| Library procedure | the procedure's inputs | the procedure | procedure contract (Section 5) |
| Forward join | none (closed by a known value) | lookup | value already reachable |

The cost of a goal satisfies the AND-OR recursion

$$V(\varphi)=\min_{a}\Big[c(a)+V_{\mathrm{joint}}\big(\{\varphi^a_i\}\big)\Big],$$

where $V_{\mathrm{joint}}\neq\sum_i V(\varphi_i)$ in general, because subgoals may share subresults or compete for resources.

A decomposition step is a construction operator. It does not guarantee optimality: equivalent derivations, such as $(a+b)^2$ as a product, as an expanded sum or as a library call, differ in cost, and a cheap step can leave an expensive residual.

### 2.4 Metareasoning: when to search further

Let $s$ be the search state (incumbent, remaining options, information and budget), and $U(s)$ the execution cost of the best accepted derivation found so far ($+\infty$ if none). The value of the search state is the optimal stopping recursion

$$V(s)=\min\Big\{U(s),\ \min_{j\in\mathcal J(s)}\big[\lambda\,d_j(s)+\mathbb E[V(s'_j)\mid s,j]\big]\Big\},$$

where $d_j$ is the search cost of option $j$. This is rational metareasoning: search further only when the expected improvement exceeds its cost.

**Dominance pruning (sound).** Let $\underline d_j$ and $\underline L_j$ be valid lower bounds on the further search cost and the achievable execution cost of option $j$. Exploring $j$ cannot strictly improve the total if
$$U(s)\le\lambda\,\underline d_j+\underline L_j .$$
Sunk search costs cancel from the comparison. If this holds for every remaining option, including any combination of options, stopping is justified.

**Termination, stated honestly.** In the current implementation, search ends because of an external cap (20,000 checks per task) and a depth bound (iterative deepening up to the generator's operation count + 1), not because dominance pruning stops it. The first accepted derivation is returned with no attempt to improve on it. The implementation therefore measures the cost of finding *a* derivation, not the optimal-stopping value. Making dominance pruning the terminating mechanism needs lower bounds $\underline d_j,\underline L_j$ for each option; computing these (for example $\underline L_j\ge$ the residual's degree) is open work. Bounds for combinations of options are also needed before stopping is justified.

**No ordering optimality claim.** Evaluating generators cheapest-first is not optimal in general. Take generators costing (search, execution) = (1, 100), (5, 90), (10, 1). In order they cost 1+5+10+1 = 17; invoking the third directly costs 11. Choosing the order is itself part of the stopping problem above.

**Learning's role.** A learned model estimates quantities this recursion needs: solvability of a subgoal, remaining cost $\widehat V(\varphi)$, or expected improvement. Invoking it is justified only if
$$J_{\mathrm{default}}(s)-J_{\mathrm{guided}}(s)>c_{\mathrm{infer}}(s)$$
at matched acceptance and coverage. $J_{\mathrm{guided}}$ is known only after the guided search has run, so this inequality is a retrospective check. The executable dispatch rule uses a bound, as dominance pruning does:
$$J_{\mathrm{default}}(s)-\underline J_{\mathrm{guided}}(s)>c_{\mathrm{infer}}(s)\quad\text{(necessary)},\qquad J_{\mathrm{default}}(s)-\overline J_{\mathrm{guided}}(s)>c_{\mathrm{infer}}(s)\quad\text{(sufficient)},$$
where $\underline J$ and $\overline J$ are certified bounds, or validation estimates with their error stated. Below the necessary bound, the learned model is never invoked. Between the two bounds, invoking it is a bet and is reported as one.

**Joint cost in estimates.** A learned $\widehat V$ that scores subgoals one at a time estimates independent cost, which overstates $V_{\mathrm{joint}}$ when subgoals share subresults. In the current code, sharing enters only through the forward table (a join closes a subgoal at zero depth) and the per-search failure memo keyed by (goal, depth). The ranker scores candidates locally and does not model sharing.

## 3. Certificates

Every value carries evidence $e$ from an evidence domain $\mathcal K$, ordered by strength. Each operation $a$ has a sound certificate transformer $\Phi_a:\mathcal K^{k_a}\to\mathcal K$, and evidence propagates along the derivation DAG, $e_v=\Phi_{a_v}(e_{p_1},\dots,e_{p_k})$.

| Evidence domain | Certificate | Example transformer |
|---|---|---|
| Exact | equality proof (here, polynomial identity) | exact ∘ exact → exact |
| Numerical | error bound | $E'\preceq\Phi_a(E)+\epsilon_a$; may amplify (e.g. $f(x)=100x$), with cross terms for products |
| Interval | enclosure | interval arithmetic |
| Probabilistic | distance bound | e.g. total variation; the reweighting bound $g_{\max}/\mu(g)$ |
| Conditional | assumptions → guarantee | assumptions union |
| Statistical | confidence | union bound on failure probabilities, or downgrade |
| None | unknown | absorbing |

Requirements: soundness (a certificate never claims more than holds), and monotonicity where the domain defines it. Subadditivity is *not* required. Shared dependencies and correlated errors are composed explicitly, not assumed independent. A missing transformer yields *unknown*, never a guess. A certificate never upgrades through reuse: a procedure used a thousand times keeps the class it was qualified at.

## 4. Verification and non-interference

Two checks with different information rights:

- $\mathrm{Verify}(x,G)$: is each step valid (types, contracts, certificate transformers)? It may read the public specification $\varphi_\tau$, because backward decomposition needs it.
- $\mathrm{Accept}_\tau(x)$: is the task solved? It may consult a protected evaluation oracle (for example hidden test cases or a reference answer).

**Non-interference.** For states $s\equiv_L s'$ that agree on all public information but may differ in protected evaluation data,
$$\mathrm{Verify}(x,s)=\mathrm{Verify}(x,s'),$$
or the output distributions agree, for stochastic verifiers. This must hold for every channel: shared mutable state, cached results, candidate metadata, and timing or resource observations. A type signature alone is not a proof. Experimentally the property is tested by varying the protected data and checking that verifier behaviour and search traces are unchanged.

**Test harness (required before any run that uses a protected oracle).** States $s\equiv_L s'$ agree on the inputs, the public specification, the library and the learned parameters, and differ only in the protected oracle. The harness runs each search under both states and requires the following to match on four channels:
- verifier outputs and the full action/outcome trace (the shared-state channel);
- cache contents and hit sequence;
- candidate metadata;
- resource and timing observations, compared as distributions over repeated runs, not as exact values.

**Status.** R8b uses no protected oracle: acceptance is exact identity against the public specification, so the property holds trivially there. The rev4 goal-aware-verifier contrast test covers the first channel only. The full four-channel harness is not built yet (Section 12).

Learning signals obey the same rule. Protected acceptance results from *completed training* tasks may train models; acceptance results from evaluation tasks may not.

## 5. Reusable procedures

A procedure enters the library through a fixed pipeline:

1. extraction from an accepted derivation;
2. generalization of instance values to typed parameters;
3. a contract (pre- and postcondition, effects, certificate class);
4. qualification by a sound rule — exact identity for exact procedures. Statistical evidence alone cannot qualify an exact procedure, and an input→output cache is not a procedure;
5. measured cost-benefit;
6. probation;
7. promotion or retirement.

Every procedure is tested on unseen inputs. A procedure with an exact inverse also contributes a decomposition step (Section 2.3).

## 6. Search components (as implemented)

| Component | Classical name | Code |
|---|---|---|
| Bottom-up enumeration with deduplication by value | observational-equivalence enumerative synthesis | `synth.forward_search` |
| Backward construction by inverses | backward chaining / goal regression | `backward.py`, `synth.Constructor('B')` |
| Factorization subgoals | AND-node decomposition | `synth.Constructor('C')` |
| Forward table joined with backward subgoals | bidirectional (meet-in-the-middle) search | `synth.Constructor('D')` |
| Shortest-first deepening, ancestor cycle check | iterative deepening AND-OR search | `Constructor.run` |
| Learned candidate ordering | learned heuristic / value estimate | `synth.Ranker` |
| Typed blocks, overlays, atomic publish | optimistic concurrency control with versioned reads | `core.py` |
| Budget reservations and settlement | resource accounting | `runtime.py` |

## 7. Experimental protocol

- Three disjoint distributions: training, validation (all model and hyperparameter selection) and a sealed test used once per preregistration.
- Thresholds are preregistered before results. A miss is reported as a miss.
- The primary metric is single-attempt success. Multi-attempt success is reported separately, because a protected terminal check turns it into pass@k.
- Mandatory baselines: uniform random; untrained; the strongest available *non-learned* method (exact construction, deterministic heuristics); learned alternatives with matched information and tuning budget; an oracle upper bound.
- Learned components are credited only for improvement over the strongest non-learned method, with inference cost included.
- Competence attribution: each claim states how much of the result comes from the specification, the decomposition rules, the candidate generator, the learned model and the library.

## 8. Integrity properties (fixed)

- Typed semantics are independent of learned preferences.
- Protection, verification and budgets are enforced by the runtime.
- Rejected attempts are charged.
- Unresolved subgoals cannot stand in for values.
- Terminal claims match their certificates.
- Non-interference holds as in Section 4.
- Publication is atomic with version-validated reads, and creating a new block conflicts on absence (version 0).

## 9. Evidence ledger

| Claim | Result | Source |
|---|---|---|
| Runtime contracts are implementable | 3,605 tests pass; 0 integrity failures in a 20k-episode fuzz; 0 protection violations under adversarial parameters | rev4–rev8 suites |
| Concurrency bug found and fixed | two creators of one new block both published; fixed by version-0 conflict | rev6 |
| Certified solve→decision chain with iterative refinement | contraction $\rho<1$ certificate; bound $\lVert b-A\hat x\rVert/m$ | rev5 |
| Procedures generalize; caches rejected | 9/9 operation pairs correct on 1,000 unseen inputs | rev6 P-PROC |
| A library pays for itself in search | 2.3–4.7× success per charged unit, qualification cost included | rev6 P-ECON |
| Goal-aware step verification hides where competence comes from | uniform 93/200 vs learned 72/200 under a goal-aware verifier | rev4 |
| Consistent training labels are necessary but not sufficient | in-distribution 0.75 → 1.0; MLP and GRU still memorize | rev7 |
| Relational, factorized encoding generalizes compositionally (route supplied) | held-out single-shot 0.69–0.87 vs GRU 0.03–0.08 | rev7 sealed |
| Distributed decision-making adds nothing at small scale | central relational ties or wins (0.81–0.87) | rev7 sealed |
| Learned whole-derivation construction from the specification alone fails | 0.33–0.43; slower than search (0.35–0.47×) | rev8 sealed |
| Exact backward construction | 100% at ~30× enumeration speed (depth 2); chains to depth 4; 88.6% on balanced trees | rev8 (exploratory) |
| Exact backward chaining on fresh chains | coverage 1.0, all seeds (R8b-Q pass) | R8b sealed |
| Factorization subgoals extend coverage | non-chain coverage 0.94–0.95 vs backward-only 0.76 (R8b-MATH pass); forward enumeration 0.46–0.54 overall | R8b sealed |
| Bidirectional join is the stronger decomposition | **refuted**: bidirectional 0.83–0.87 non-chain vs factorization 0.94–0.95, with more checks, on every seed | R8b sealed |
| Learned ordering beats the strongest math arm and the registered heuristic | passes as registered: 0.66–0.74× checks of factorization, 0.43–0.60× of the bidirectional heuristic, faster wall time (R8b-LEARN, R8b-ECON pass) | R8b sealed |
| Learned ordering beats a simple heuristic on the *same* search | **no**: 0.96–1.03× the checks of heuristic-ordered factorization (extra arm), and slower in wall time. By Section 7's rule, the learned model earns ≈0 | R8b sealed (non-gating arm) |
| Integrity (R8b-INT) | **failed as registered** (seeds 31, 32): the cause was the *verifier* — numpy coerced intermediate powers in [2⁶³, 2⁶⁴) to float and rejected exactly correct constructions (exact polynomial identity held for all). Fixed with exact integers plus a regression test; corrected counts come from the replay | R8b sealed; `test_rev8.py` |

**R8b alignment audit (before any gate is called).** Compared with the preregistration:
- The cap (20,000), seeds, training split, arms and the independent verifier match.
- Cap hits count as coverage failures. They are not reported separately in the original summaries.
- **Gap:** the preregistered acceptance requires a construction with no more operations than the generator used ("≤ op budget"), but the gate code does not enforce it, and the original run kept only per-arm summaries. A deterministic replay (`experiments/replay_r8b.py`, rows kept) applies the budget per task, counts cap hits, and checks that it reproduces the original coverage and check counts. Gates are computed under the preregistered definition. Wall-time comparisons use the original run, because the replay runs at different machine load.
- **Disclosed deviations:**
  - iterative deepening and the ancestor cycle check were added after registration, tested on dev seed 999 only;
  - the search depth bound (generator op count + 1) is derived from the op budget;
  - arm D's precomputed forward table (294 objects of size ≤ 2) is not reported separately and is negligible;
  - arm Hc (heuristic ordering on C) is an extra, non-gating arm.

## 10. Research questions

1. **Joint decomposition and representation.** Does choosing subproblems and representations jointly reduce cost compared with choosing them independently?
2. **Transferable metareasoning.** Does a learned estimate of remaining cost or solvability transfer across domains, operation families and decomposition shapes, and pay for its inference?
3. **Certificate-preserving synthesis.** Can the system discover, compose and retain procedures with sound guarantees while lowering lifecycle cost?

Each of these is falsified by its own measurement. Failing one does not invalidate the others.

## 11. Relation to existing fields

Bilevel optimization; mixed-integer optimization; stochastic shortest paths; optimal stopping; rational metareasoning; enumerative and deductive program synthesis; AND-OR search; equality saturation; abstract interpretation; proof-carrying code; algorithm selection; continual learning; information-flow security. Any contribution lies in a specific, measured integration, and is claimed only after a literature review and comparison with existing implementations.

## 12. Deferred

Open before the next preregistration: the four-channel non-interference harness (Section 4); lower bounds that let dominance pruning terminate search (Section 2.4); peak-memory and solver-call logging (Section 2.2).


Consumer integration (including BrainOS); distributed decision-making beyond a configuration flag; structural self-modification of the learner; general theorem proving; claims of novelty or general intelligence.

---

## Appendix A. Former names

| Revisions 4–8 | Revision 9 |
|---|---|
| UCA-Core / Runtime / Fabric / Development / Lab | certificates and semantics / execution and accounting / learned components / procedure library / experimental protocol |
| Obligation, placeholder | subgoal (goal specification) |
| Obligation contract | subgoal specification with reconstruction |
| Backward obligation construction | backward chaining by exact inverses |
| Fabric, units, F0/F1 | learned model (GRU, relational encoder) |
| Goal-blind verification | non-interfering step verification |
| Terminal acceptance | acceptance test |
| Dispatch order, selection-overhead gate | metareasoning: value of computation, invoked only when it pays |
| Qualification classes | certificate (evidence) domains |
| Ratchet | regression guard on execution configurations |
| UCA-Task, task recurrence | endogenous decomposition (Section 2.3); dynamic re-specification deferred |
| Least admissible computation | inner problem of Section 2.2 |
| Ω = (T, H, M, S, R) | search state, learned parameters, values with certificates, library, resource ledger |
