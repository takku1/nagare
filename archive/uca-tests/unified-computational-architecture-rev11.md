# Resource-Bounded Program Synthesis with Endogenous Decomposition, Refinement, Composable Certificates and Learned Metareasoning

**Revision 11** of the Unified Computational Architecture (UCA) specification. **Status:** draft, 2026-12-09; structural consolidation the same day (S1–S7). **Supersedes** revision 10 and its amendment 1, archived in `docs/archive/2026-12-09-uca-rev10/`.

Revision 11 makes one object, the search state $s$, organize the whole formulation. Bounds, costs, residuals, the stopping recursion and both admission tests are functions of $s$, and refinement is one operator. Top-level section numbers, and subsections 2.3 (decomposition) and 2.4 (metareasoning), are unchanged from revision 10, so code and test citations still resolve.

**Rule of change:** any section may be rewritten when experimental evidence contradicts it. Preregistered thresholds change only through a new preregistration. The integrity properties of Section 8 do not change.

## 0. Changes in force

One table replaces revision 10's change list, its amendment and revision 11's first change list. IDs are kept because code, tests and reports cite them. Status is one of: *in force*, *experimental*, *revised* (replaced by the named row) or *done*.

| ID | Change | Section | Evidence | Status |
|---|---|---|---|---|
| C1 | Factorization is the default composite step; the forward join is optional | 2.3 | R8b: non-chain 0.94–0.95 vs bidirectional 0.83–0.87, fewer checks, every seed | in force |
| C2 | The default search has no learned component | 2.4, 6 | R8b and the 10.1 replay: learned ordering 0.96–1.03× the checks of the matched heuristic, slower, lower coverage under the op budget | in force |
| C3 | The learned model's next role is a cost estimate | 2.4 | C2 | revised by A1 |
| C4 | Verifiers are qualified components: exact arithmetic, mutation and extreme-value tested | 4, 8, 13 | R8b-INT: a float-coercion bug rejected correct answers | in force |
| C5 | Experiments keep per-task rows, compute gates from rows with tested functions, log peak memory and resume | 7 | R8b: rows lost, op budget not enforced, replay killed by memory pressure | in force |
| C6 | Every added component is compared against a matched baseline on the same search | 2.4 | R8b: the registered heuristic ran on a different search | in force; generalized by S3 |
| C7 | Tests are organized by what they protect (Section 13) | 13 | consolidation of the rev4–rev9 suites | in force |
| A1 | Three classes of cost estimate; only proven lower bounds prune or terminate | 2.4 | soundness: an overestimate prunes the optimum | in force |
| A2 | Bounds are conditional on the state and on the cost model | 2.4 | 10.2: the straight-line bound gives 4 for $x^{16}$; the tree optimum is 15 | in force; restated by S5 |
| A3 | Every operation is charged exactly once | 2.2 | accounting soundness | in force; made structural by S2 |
| A4 | Two objectives: (i) cost to the first valid derivation, (ii) total cost of the returned derivation | 2.2 | 10.2: solved tasks are 91–100% optimal, so (i) and (ii) can diverge | in force |
| A5 | Online search, ordering, stopping and refinement read only the public specification | 2.1, 4, 8 | non-interference | in force |
| A6 | Deterministic proposers come before any learned proposer | 2.5 | C2 | in force |
| A7 | Five test requirements: differential, exhaustive optimality, accounting conservation, bound admissibility, metamorphic | 13 | soundness of bounds and ledgers | in force |
| A8 | Phased roadmap with exit criteria | 12 | — | revised by R7 |
| R1 | Refinement joins construction in the action space | 2.3, 2.6 | 10.2: the remaining gap is coverage (4–6% unsolved, mostly balanced depth-3), not economy | experimental |
| R2 | Residual extension $G=\widehat P+r$ expresses cancellation, which term partitions cannot | 2.5, 2.6 | known gap of term partitions | experimental |
| R3 | Retained alternatives are charged state under a memory ceiling | 2.1, 2.2 | C5's memory failure | in force |
| R4 | The derivation DAG and an optional constraint graph are distinct | 2.1, 2.6 | coupled revision is not exercised by single-output synthesis | in force |
| R5 | Mechanisms from the sequence-refinement design that are not imported | 2.6 | external review | in force |
| R6 | Degree bound per cost model | 2.4 | 10.2 reference solver | revised by S5 |
| R7 | Roadmap phases 11.1–11.9 | 12 | 10.1 and 10.2 done | in force |
| S1 | One state with components $M,\mathcal L,\mathcal D,\mathcal P,\mathcal R,\theta$ (split into $\Sigma,\sigma$ by S8); every bound, cost and residual is a function of $s$ | 2.1 | consolidation: state-conditionality was argued separately in A2, R3 and Section 2.6 | in force |
| S2 | The cost is defined by a ledger of events, each charged once; A3 holds by construction | 2.2 | consolidation | in force |
| S3 | One admission rule for any added component, learned or not; the refinement economic test is an instance | 2.4 | consolidation of C6 and the refinement test | in force |
| S4 | One refinement operator: put a hole in a context built from $\widehat x$, solve the hole's requirement, splice the result in. Reconstruction from scratch is its degenerate case | 2.6 | consolidation; the external proposal's mapping was corrected (residual extension keeps $\widehat x$; the alternatives store is a state component, not a refinement case) | in force (experimental mechanism) |
| S5 | Bound as a function of the cost model and of the most permissive degree gain in $\mathcal A\cup\mathcal L$; a procedure without a checked declaration disables degree pruning | 2.4 | soundness: a declared gain is not itself a lower bound, so "max of declared gains" would be unsound | in force |
| S6 | Test layer B (bounds) | 13 | A1, A7 | in force |
| S7 | The component table is indexed by state component, with status and phase | 6 | consolidation | in force |
| S8 | The state splits into persistent $\Sigma=(\mathcal L,\theta)$ and per-task $\sigma=(M,\mathcal D,\mathcal P,\mathcal R)$; $\mathcal P$ is task-local, and reuse across tasks goes only through promotion into $\mathcal L$ | 2.1, 5 | second review: carrying $\mathcal P$ across tasks blurred the inner/outer boundary | in force |
| S9 | Goal cost $W(\varphi\mid\sigma)$ and search value $V(s)$ use distinct symbols; $V(s)$ is cost-to-go, sunk cost excluded, every term in ledger units | 2.3, 2.4 | second review: $V$ named two quantities, and the units in the pruning inequality were implicit | in force |
| S10 | $\mathrm{Inv}$ is a partial function; refinement is copy-on-write in a DAG | 2.6 | second review: in a DAG, replacing a shared node would silently change other parents | in force |
| S11 | The degree bound states its ring and a degree-gain parameter $K$; an unverified procedure sets $K=\infty$ | 2.4 | second review | in force |
| S12 | Dispatch rule uses bounds on both sides | 2.4 | third review: an unconstrained estimate of the default could wrongly forbid a call (A1's error, one level up) | in force |
| S13 | Bound composition: max always; sums only over disjoint ledger events | 2.4, 13 | third review: 11.2 combines bounds that layer B had only tested one at a time | in force |
| S14 | Run-level risk budget for statistical bounds (union bound) | 2.4 | third review: A1's risked tier did not say how risk accumulates over a run | in force |
| S15 | $W_{\mathrm{joint}}$ is defined over joint derivations; search reports an upper bound | 2.3 | third review: the order-only minimum depended on which derivations were chosen | in force |
| S17 | Statistical pruning is inactive until a phase preregisters it | 2.4, 8 | review 6: Section 2.4 permitted what Section 8 forbids | in force |
| S18 | Ledger charges are provisional during search and settled at termination; decisions use the lower of the two charges | 2.2 | review 6: whether an event materializes a node of $x$ is known only at the end | in force |
| S19 | $V^\star$ is the least execution cost, a lower bound on $W$, not equal to it | 2.3, 13 | review 6: the reference solver measures execution cost only | in force |
| S20 | A failed task costs its spent ledger plus a preregistered penalty; degree bounds are clamped at 0 and tested from intermediate states | 2.2, 2.4, 13 | review 6: a component could look cheap by failing fast | in force |
| S21 | Phase 11.1 bound set: multiplications plus additions under tree and straight-line cost, a total-operation bound under gain $K$, and a depth bound used by the search | 2.4, 6, 13 | phase 11.1 build; exhaustive layer-B tests | in force |
| S16 | Channel 4 is stated as the test it is (rank-sum location shift), not "distributions" | 4 | third review: the text claimed more than the harness certifies | in force |

## 1. Problem statement

A task $\tau$ supplies inputs, a public specification $\varphi_\tau$ (what must hold of the output), an accuracy requirement $\epsilon_\tau$ and a resource budget $B_\tau$. The system must produce a program (a derivation) $x$ whose output satisfies $\varphi_\tau$, with a certificate that it does, while spending as little as possible on execution, on finding $x$, and over many tasks on building and maintaining reusable components.

The question: **how should a system allocate computation between deriving, searching, learning and reusing, when the cost of deciding is itself part of the cost?**

## 2. Formulation

### 2.1 Search state and the lifecycle (outer) problem (S1)

The state is $s=(\Sigma,\sigma)$ (S8). The persistent part $\Sigma=(\mathcal L,\theta)$ is read-only during a task. The per-task part $\sigma=(M,\mathcal D,\mathcal P,\mathcal R)$ starts fresh for each task and is the only part search mutates.

| Component | Part | Meaning |
|---|---|---|
| $M$ | per-task $\sigma$ | available values, each with its certificate (Section 3) |
| $\mathcal L$ | persistent $\Sigma$ | procedure library (Section 5) |
| $\mathcal D$ | per-task $\sigma$ | derivation DAG: what is computed from what |
| $\mathcal P$ | per-task $\sigma$ | task-local store of alternatives: for each public subgoal key $i$, a set $D_i\subseteq\mathcal X_i$ of qualified constructions with costs and certificates (the goods), plus the failure memo (the nogoods) |
| $\mathcal R$ | per-task $\sigma$ | resource ledger: the events of Section 2.2 |
| $\theta$ | persistent $\Sigma$ | learned parameters |

An optional constraint graph $G_c$, recording which values must stay mutually compatible, is reserved for domains with coupled constraints (phase 11.5; R4). No current domain has one.

Every quantity below is a function of the state: a bound $\underline L(\varphi\mid s)$, an action cost $c(a\mid s)$, a goal cost $W(\varphi\mid s)$, a residual $r(\widehat x\mid\varphi_\tau)$. Residuals, bounds, ordering, stopping and refinement read only the public specification $\varphi_\tau$ (A5). An entry in $\mathcal P$ is valid only for the $(\mathcal A,\mathcal L)$ it was computed under. Changing either invalidates it, just as it invalidates bounds.

**Lifecycle problem.** The persistent state is updated only between tasks, by an adaptation policy $\alpha$: $\Sigma_{n+1}=\alpha(\Sigma_n,\mathcal H_n)$, where $\mathcal H_n$ is task $n$'s trace.
$$\min_{\alpha}\ \mathbb E_\alpha\Big[\sum_{n\ge 0}\gamma^n\big(J_{\tau_n}(\Sigma_n)+C_{\mathrm{adapt}}(\Sigma_n,\Sigma_{n+1})+C_{\mathrm{maint}}(\Sigma_n)\big)\Big].$$
Savings from reuse appear only through lower $J_\tau$; there is no separate savings term. A temporary cost increase to acquire a capability is allowed when it lowers the discounted total. Offline training cost goes in $C_{\mathrm{adapt}}$ and is always reported (R8b's rankers: $2.7\times10^6$–$3.6\times10^7$ checks per seed). $\mathcal P$ does not survive the task. A construction worth keeping is extracted and qualified through the Section 5 pipeline into $\mathcal L$, which is the only route for reuse across tasks; its upkeep is $C_{\mathrm{maint}}$.

### 2.2 Task (inner) problem and the cost ledger (S2)

With $\Sigma$ fixed, a search policy $\pi$ produces a history $H_\tau$ of events and ends in a derivation $x$. Each event $e$ is one operation actually performed: a generated candidate, a check, a verification, a retained alternative, a revalidation or a materialized value. The ledger records each event once, with a unit and a role:
$$C_{\mathrm{total}}(\pi,\tau)=\sum_{e\in H_\tau}\kappa(e),\qquad \kappa(e)=\begin{cases}c_{\mathrm{exec}}(e) & \text{the event materializes a node of } x\\ \lambda\,c_{\mathrm{search}}(e) & \text{otherwise.}\end{cases}$$

A node of $x$ computed during search and reused is materialized once and charged once.

**Provisional and settled charges (S18).** Whether an event materializes a node of $x$ is known only when the search ends. During search every event is charged provisionally at $\lambda\,c_{\mathrm{search}}(e)$. At termination the events that materialized nodes of $x$ are settled at $c_{\mathrm{exec}}(e)$, and $C_{\mathrm{total}}$ is the settled sum. Mid-search decisions (Section 2.4) need lower bounds that hold whichever way an event settles, so they use $\kappa_{\min}(e)=\min\big(\lambda\,c_{\mathrm{search}}(e),\,c_{\mathrm{exec}}(e)\big)$. With $\lambda=1$ and unit costs both charges agree. Nodes of $x$ never materialized during search are charged at execution. So A3 (charge once) holds by construction, and the conservation test of Section 13 checks the schema, not each experiment. Checks and operations are different units. $\lambda$ converts between them; with $\lambda\ne1$, $J$ is a weighted preference, and reports also give both totals unweighted.

$$J_\tau(\Sigma)=\inf_{\pi}\ \mathbb E_\pi\big[C_{\mathrm{total}}(\pi,\tau)\big]\quad\text{s.t.}\quad \mathrm{Accept}_\tau(x)=1,\ \mathrm{Verify}(x)=\mathrm{pass},\ \mathcal E(x)\preceq\epsilon_\tau,\ R(H_\tau)\preceq B_\tau .$$

- $\mathcal E(x)$ is the certified error. In exact domains, polynomial synthesis included, $\epsilon_\tau=0$ and the constraint is exact equality; a nonzero $\epsilon_\tau$ applies only in numerical domains (Section 3).
- $R$ is the resource vector: checks, CPU time, wall time, peak memory and solver calls. Its components aggregate differently; peak memory is a maximum, and retained alternatives count toward it (R3). A candidate cap alone is not a budget.
- $\mathrm{Accept}$ (task solved, may consult a protected oracle) and $\mathrm{Verify}$ (each step valid, public) are distinct.
- **Failure cost (S20).** A task that ends without an accepted derivation costs its spent ledger plus a preregistered penalty $F_\tau$; the default is $F_\tau=B_\tau$ in ledger units, the cost of running to the budget. So $J$ is defined on every task, and a component cannot look cheap by failing fast. Coverage is still reported separately, and a budget hit is recorded as a failure.
- **Two objectives (A4).** (i) Cost to the first valid derivation: checks, wall time, coverage. (ii) Total cost of the returned derivation, against the reference optimum $V^\star$ where one exists. Both are reported; neither replaces the other.
- **Required logging (C5).** Per task: checks, wall time, peak resident memory, solver calls, outcome (accepted, rejected or budget hit) and the derivation.

### 2.3 Action space and decomposition steps

$$\mathcal A(s)=\mathcal A_{\mathrm{construct}}(s)\cup\mathcal A_{\mathrm{refine}}(s)\cup\mathcal A_{\mathrm{verify}}(s)\cup\mathcal A_{\mathrm{stop}}(s).$$

**Construction** applies a decomposition step, which replaces a goal $\varphi$ by subgoals and a reconstruction function:
$$\varphi\ \longrightarrow\ \big(\{\varphi_1,\dots,\varphi_k\},\ \psi\big)\quad\text{with}\quad\Big(\textstyle\bigwedge_i \varphi_i(y_i)\Big)\Rightarrow\varphi\big(\psi(y_1,\dots,y_k)\big).$$

| Step | Subgoals | Reconstruction | Domain condition | Status |
|---|---|---|---|---|
| Additive inverse | $\varphi-x$ | $y+x$ | always | default |
| Subtractive inverses | $\varphi+x$, $x-\varphi$ | $y-x$, $x-y$ | always | default |
| Exact division | $\varphi/x$ | $y\cdot x$ | $x$ divides $\varphi$ exactly | default |
| Factorization | $A$, $B$ with $\varphi=A\cdot B$ | $y_1\cdot y_2$ | integer factorization exists | **default (C1)** |
| Library procedure | procedure inputs | procedure | procedure contract (Section 5) | default when the library is non-empty |
| Forward join | none | lookup | value already reachable | optional (C1) |
| Additive split | $A$, $B$ with $\varphi=A+B$ | $y_1+y_2$ | a proposed split (Section 2.5) | experimental, phase 11.3 |

Every step's reconstruction has a layer-P property test.

**Goal cost (S9).** $W(\varphi\mid s)$ is the least ledger cost of a derivation of $\varphi$ from state $s$:
$$W(\varphi\mid s)=\min_a\big[c(a\mid s)+W_{\mathrm{joint}}(\{\varphi^a_i\}\mid s)\big],$$
where $W_{\mathrm{joint}}(\{\varphi_1,\dots,\varphi_k\}\mid s)$ is the least ledger cost of a **joint derivation**: one derivation DAG, built from $s$, containing a solution of every $\varphi_i$, in which later subgoals may reuse values and constructions produced for earlier ones. Choosing the joint derivation fixes the order and the intermediate states, so the minimum is well defined. Solving the subgoals separately is one joint derivation, so $W_{\mathrm{joint}}\le\sum_iW(\varphi_i\mid s)$, with equality when nothing can be shared. Under tree cost execution never shares, so sharing lowers only the search part of the ledger. Two uses:
- the **reference solver** computes the least **execution** cost (S19), $V^\star(G)=\min_x\sum_{v\in x}c_{\mathrm{exec}}(v)$ under tree cost from the inputs alone, exactly on small domains. Every node of a returned derivation is charged $c_{\mathrm{exec}}$, so $V^\star(G)\le W(G\mid s_0)$, with equality only when search costs nothing. It establishes $V^\star$, not the least total cost;
- the **search** never computes $W_{\mathrm{joint}}$. Its schedule's realized cost is an upper bound on it, and $\sum_i W$ from a per-subgoal estimator is also an upper bound. Neither may be used as a lower bound.

Steps are construction operators and carry no optimality guarantee.

**Refinement** applies the operator of Section 2.6. **Verify** runs a certificate check. **Stop** returns the incumbent.

**Measured standing (R8b and 10.2; 4 inputs, add/sub/mul).** Backward chaining alone: chains 100%, non-chain 76%. With factorization: non-chain 94–95%. Solved tasks are 91–100% optimal. The remaining failures are in balanced depth-3 trees, which need an additive split, and no default step provides one.

### 2.4 Metareasoning: when to search further

**Search value (S9).** $V(s)$ is the expected **cost-to-go** from state $s$. Cost already in the ledger is sunk and excluded. Every term is in ledger units (Section 2.2):
- $U(s)$ is the remaining cost of returning the incumbent, the best derivation so far certified against the **public** specification (A5). An incumbent node materialized during search was charged then, to search, and is sunk; a node never materialized is charged at execution. So $U(s)$ is the execution cost of the incumbent's unmaterialized nodes.
- $c(a\mid s)=\lambda\,c_{\mathrm{search}}(a\mid s)$ is the ledger cost of the search events action $a$ generates.
$$V(s)=\min\Big\{U(s),\ \min_{a\in\mathcal A(s)}\big[c(a\mid s)+\mathbb E[V(s'_a)\mid s,a]\big]\Big\}.$$
Refinement adds actions; it does not change the recursion.

**Dominance pruning (sound).** With proven lower bounds $\underline c(a\mid s)\le c(a\mid s)$ and $\underline L(a\mid s)$ on the cost-to-go after $a$, both in ledger units, action $a$ cannot strictly improve on the incumbent if $U(s)\le\underline c(a\mid s)+\underline L(a\mid s)$. Stopping is justified when this holds for every remaining action and every combination of actions.

**No ordering optimality claim.** Cheapest-first is not optimal in general. Generators (1, 100), (5, 90), (10, 1) cost 17 in order and 11 directly (permanent test).

**Termination (current implementation).** Search ends at a check cap and an iterative-deepening depth bound, and returns the first accepted derivation. It measures objective (i) only. Dominance-terminated search is phase 11.2.

**Cost estimates (A1).**

| Class | Guarantee | Permitted use |
|---|---|---|
| Proven lower bound $\underline L(\cdot\mid s)$ | $\underline L\le V^\star$ by proof, under stated assumptions | sound pruning and termination |
| Statistical lower bound | $\Pr[\underline L>V^\star]\le\alpha$ | **inactive (S17)**: Section 8 allows only proven bounds to prune. A phase may enable it only by preregistering a risk budget, and its runs are reported as risked |
| Unconstrained estimate $\widehat V_\theta$ | none | ordering and expected-value decisions; never pruning |

A learned model may propose a bound or a relaxation. It becomes a proven bound only after an independent check: learning proposes, mathematics validates.

**Run-level risk (S14; applies only once S17 is lifted).** Each pruning decision that uses a statistical bound is a ledger event carrying its failure probability $\alpha_e$, conditional on the history so far. A run declares a budget $\alpha_{\mathrm{run}}$ and may make such decisions only while $\sum_e\alpha_e\le\alpha_{\mathrm{run}}$. By the union bound, $\Pr[\text{any risked prune in the run was unsound}]\le\sum_e\alpha_e\le\alpha_{\mathrm{run}}$, including when later decisions depend on earlier ones. Reports give $\alpha_{\mathrm{run}}$ and the amount spent. Proven bounds spend nothing.

**Bound composition (S13).** If each $\underline L_i\le V^\star$, then $\max_i\underline L_i\le V^\star$, always. A sum of bounds is admissible only when the bounds cover disjoint sets of ledger events. $\underline c(a\mid s)+\underline L(a\mid s)$ in dominance pruning qualifies: the search events of $a$, and the cost-to-go after $a$. A sum of per-subgoal bounds bounds $W_{\mathrm{joint}}$ only for ledger components that cannot be shared, such as execution under tree cost. Bounds on overlapping quantities, such as degree and depth bounds on the same tree, combine by max only.

**Structural degree bound (A2, S5, S11).** The domain is $\mathbb Z[x_1,\dots,x_n]$ with total degree, so $\deg(f\pm g)\le\max(\deg f,\deg g)$ and $\deg(fg)\le\deg f+\deg g$. By convention $\deg 0=0$; inputs have degree 1. Let $d$ be the goal's degree and $m\ge1$ the highest degree among values in $M$. Let $K$ be the largest degree gain allowed in $\mathcal A\cup\mathcal L$, meaning each charged operation's output degree is at most $K$ times the sum of its input degrees. Base operations give $K=1$, a verified procedure contributes its declared gain, and an unverified procedure sets $K=\infty$, which disables degree-based pruning. For $K=1$:
$$\underline L(f\mid s)=\max\big(0,\ b(f\mid s)\big),\qquad b(f\mid s)=\begin{cases}\lceil d/m\rceil-1 & \text{tree cost (no sharing; the implemented metric)}\\[2pt] \lceil\log_2(d/m)\rceil\ \text{multiplications} & \text{straight-line cost (shared subexpressions)}\end{cases}$$
The clamp handles $d\le m$, including the zero goal (S20), and the bound is 0 when $f$ is already in $M$. Under tree cost, a tree with $n$ operations has $n+1$ leaves, each of degree at most $m$. The bound is stated for any state, not only the initial one: $M$ may hold intermediate values of higher degree, and the layer-B test checks it from such states. Under straight-line cost, each multiplication at most doubles the maximum degree. Derivations contain only charged operations from $\mathcal A\cup\mathcal L$. Exact division is a backward search step (Section 2.3) whose reconstruction is a multiplication, so it never appears as an operation in a derivation and needs no case in the proof. If a division primitive were ever added, $\deg(f/g)=\deg f-\deg g\le\deg f$ keeps the bound valid. **Phase 11.1 bound set (S21, `uca/bounds.py`).** A tree with $a$ multiplications has degree at most $m(a+1)$: an addition keeps the larger side's bound, and a multiplication adds $m(a_l+1)+m(a_r+1)=m(a+1)$. So the degree bound above counts multiplications only. If every leaf is a coefficient-1 monomial and $f$ is not one, some addition or subtraction occurs, which also covers $f=0$ and negative coefficients; with any other leaf this additive bound is 0. Multiplications and additions are disjoint sets of operations, so under $K=1$ the two bounds add (S13): $\underline L_{\mathrm{tree}}=\max(0,\lceil d/m\rceil-1)+[\text{addition needed}]$, and the same with $\lceil\log_2(d/m)\rceil$ under straight-line cost. For $K>1$ a tree with $n$ operations has degree at most $m(n+1)K^n$, and a straight-line program at most $m(2K)^n$. These bound all operations, so they overlap the additive bound and combine with it by max. The search uses a depth form: with leaves of degree at most $m_{\mathrm{leaf}}$, depth $t$ reaches degree at most $m_{\mathrm{leaf}}2^t$, so a goal is pruned when $\lceil\log_2(d/m_{\mathrm{leaf}})\rceil$ exceeds the remaining depth (`Constructor(bound=True)`). Each declared gain must pass a layer-B test. Taking the largest bound that any one procedure would allow is unsound, because a declared gain is not a lower bound on cost. The bound counts operations, so a procedure of cost $c_p>1$ is treated as cost 1. That is sound but weak; a bound per unit of ledger cost, needed once the library enters the search (11.7), is a phase 11.1 deliverable. Two figures motivate this. The generator's op count exceeds the true optimum on 24–62% of tasks, depending on topology, so budgets must come from bounds, not from the generator. And the straight-line bound, applied to tree cost, gives 4 for $x^{16}$, where the tree optimum is 15.

**Admission rule (S3; generalizes C2 and C6).** A component $k$ added to a search $S$ is admitted only if, on held-out tasks,
$$\mathrm{cov}(S{+}k)\ge\mathrm{cov}(S{+}h),\qquad J(S{+}k)\le(1-\delta)\,J(S{+}h),\qquad \text{objective (ii) no worse},$$
where $h$ is the strongest matched alternative on the **same** $S$ and $\delta$ is preregistered. $J$ includes failed tasks at their failure cost (S20). A component that raises coverage is credited through that failure cost, never by dropping failures; objective (ii) is compared on tasks both arms solve. Every cost of $k$ is already in $J$ through the ledger: inference, retention, revalidation. Instantiations:
- *learned component:* $h$ is the best fixed heuristic, and offline training is reported in $C_{\mathrm{adapt}}$;
- *refinement mechanism:* $h$ is $S$ without it. The rule then reads $C_{\mathrm{repair}}+C_{\mathrm{retention}}+C_{\mathrm{revalidation}}<C_{\mathrm{reconstruction}}$ at matched coverage;
- *structural bound or proposer:* $h$ is $S$ without it.

$J$ is a task-level expected cost over the task distribution, so it decides admission, not individual calls. At dispatch time, mid-search in a state $s$, a learned component compares **bounds** on remaining cost, all in ledger units (S12). Let $[\underline W_{\mathrm{default}}(s),\overline W_{\mathrm{default}}(s)]$ bound the remaining cost without it (for example, $\overline W_{\mathrm{default}}\le U(s)$ when an incumbent exists), and $[\underline W_{\mathrm{guided}}(s),\overline W_{\mathrm{guided}}(s)]$ the remaining cost with it. Then: never invoke when $\overline W_{\mathrm{default}}-\underline W_{\mathrm{guided}}\le c_{\mathrm{infer}}$; always invoke when $\underline W_{\mathrm{default}}-\overline W_{\mathrm{guided}}>c_{\mathrm{infer}}$; otherwise the call is a reported bet. An unconstrained estimate may rank bets, but it never decides either sure case.

**Joint cost.** A per-subgoal estimator models independent cost and overstates $W_{\mathrm{joint}}$ under sharing. The default search shares only through the failure memo in $\mathcal P$, keyed by (goal, depth).

### 2.5 Proposers for additive splits (A6)

For $P=\sum_{\alpha\in A}c_\alpha x^\alpha$ with $m=|A|$ terms there are $2^{m-1}-1$ unordered term bipartitions, too many to enumerate beyond small $m$, and term partitions cannot express cancellation ($P=(P+Q)-Q$). A proposer returns either a term split $P=P_{A_1}+P_{A_2}$ or a part $\widehat P$ for a residual extension $P=\widehat P+(P-\widehat P)$ (Section 2.6), which can cancel. One ordered list; each entry needs a layer-P property before it enters search:

1. **Common-factor grouping:** terms sharing a nontrivial factor (a GCD over term subsets), so that each part factors.
2. **Variable-interaction components:** connected components of the graph that joins variables co-occurring in a monomial.
3. **Horner extraction:** $P=x\cdot Q+R$ for a chosen variable $x$.
4. **Residual part:** a factorable sub-sum, a subexpression of a failed attempt, or a stored near-goal from $\mathcal P$, as $\widehat P$.
5. **Bounded enumeration:** all bipartitions for $m\le m_0$, with $m_0$ preregistered.

A learned proposer is considered only if this list leaves a measured gap on balanced depth-3 trees, and is admitted only under S3.

### 2.6 Refinement: one operator (R1–R5, S4)

Refinement starts from a candidate $\widehat x$ that fails the public specification $G$ and keeps as much of it as possible.

**Operator.** Choose a context $C[\square]$: a derivation with one hole, built from $\widehat x$ either by cutting out one of its subtrees or by placing $\widehat x$ as an operand of a new root. The hole's requirement is given by a partial function (S10)
$$\mathrm{Inv}(C,G)\rightharpoonup\rho,$$
which applies the inverse steps of Section 2.3 from the root of $C$ down to $\square$. It is undefined ($\bot$) if any step has no exact inverse; $\mathrm{Inv}(\square,G)=G$. Then
$$\mathrm{Refine}(\widehat x,C)=C\big[\mathrm{Build}(\rho\mid s)\big],$$
where $\mathrm{Build}$ consults the store $\mathcal P$ before constructing. Revalidation rechecks the certificates on the path from the hole to the root, and then runs Verify.

**Copy-on-write (S10).** In a DAG a node can have several parents. Refinement never mutates a node in place. Each node on the hole-to-root path is replaced by a new version, and a shared node keeps its identity, value and certificate for its other parents. So "unchanged" means identical node, value and certificate, and the rule matches the versioned, atomically published blocks of Section 8.

| Instance | Context $C$ | Requirement $\rho$ | Condition | Status |
|---|---|---|---|---|
| Reconstruction (degenerate) | $\square$ (hole at the root) | $G$ | none | the baseline |
| Localized repair (large neighborhood search) | $\widehat x$ with the subtree at position $p$ replaced by $\square$ | inverse steps along the path from the root to $p$ | every step on the path is exact | experimental (11.4) |
| Residual extension, additive (defect correction) | $\widehat x+\square$, a new root with $\widehat x$ as its left operand | $G-\mathrm{poly}(\widehat x)$ | always; expresses cancellation (R2) | experimental (11.3) |
| Residual extension, multiplicative | $\widehat x\cdot\square$ | $G/\mathrm{poly}(\widehat x)$ | exact division | experimental (11.3) |
| Coupled revision (block search over $G_c$) | several holes forming a cut in the constraint graph | joint, not separable | constraint graph present (R4) | deferred to 11.5 |

The alternatives store $\mathcal P$ is not an instance. It is the state that $\mathrm{Build}$ reads and that refinement writes; its retention is charged (R3).

**One property (layer P).** For every context with $\mathrm{Inv}(C,G)\ne\bot$ and every $y$ meeting the requirement: $\mathrm{poly}(C[y])=G$; every node off the hole-to-root path keeps its identity, value and certificate (copy-on-write); and revalidation touches exactly that path.

**Residuals** are per constraint, against the public specification only, and never summed into a scalar. Each is either exact or certified within a bound. An exact context takes only exact requirements: if any inverse step is inexact, or the requirement carries only a certified bound, $\mathrm{Inv}=\bot$. A bounded residual may feed only a context whose requirement is stated with that bound. In polynomial synthesis, the residual is exact: $G-\mathrm{poly}(\widehat x)$. In linear algebra it is $b-A\widehat x$ with a certified norm bound. In numerical approximation it is the certified error beyond $\epsilon_\tau$. In program synthesis it is the unsatisfied postconditions, and in symbolic derivation the unresolved subgoals.

**Coupled constraints.** With $x+y=10$ and $xy=21$, revising $x$ alone breaks both constraints; revising both together satisfies them. Single-output polynomial synthesis has no such coupling, so this instance waits for a coupled-constraint benchmark (11.5).

**Rejected knob settings (R5).** Each has its reason:
- an unbounded context (a hole over everything), which is reconstruction paid for at repair prices;
- unbounded retention in $\mathcal P$, which can cost more than regeneration;
- a Build or selection policy driven by strict lexicographic descent or a greedy value-of-computation ratio, neither of which is an optimal sequential policy (Section 2.4 is the policy);
- residuals aggregated into one scalar, or statistical feasibility used in place of a certificate;
- acceptance checks against the protected oracle during search (A5).

Normalized beliefs, token-level and linguistic scoring and neural sequence refinement are domain-specific and deferred.

## 3. Certificates

Every value carries evidence $e\in\mathcal K$, and each operation has a sound transformer $\Phi_a:\mathcal K^{k_a}\to\mathcal K$ propagated along the derivation DAG. Each evidence domain is a preorder $(\mathcal K,\sqsubseteq)$, ordered by strength, with *unknown* as its least element. A transformer is monotone wherever the domain defines monotonicity. This is the abstract-interpretation reading of the table below.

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
4. resource and timing observations. The harness compares interleaved timing samples with a Mann–Whitney rank-sum test (default 15 repetitions, $\alpha=0.01$). That detects a shift in location, not every difference between distributions, and the channel's guarantee is stated at that strength.

The harness that tests this (`uca/lab/noninterference.py`) must detect a deliberately leaky search as a **positive control**. A harness that cannot detect a known leak certifies nothing.

**Status (built).** The harness runs the default search under two oracles. The honest search is clean on all four channels. Three leaky variants are each flagged on their own channel: oracle-guided ordering on metadata, an oracle-keyed cache entry on cache, and an oracle-dependent 4 ms delay on timing (`tests/contracts/verification/test_noninterference.py`). Smaller or shape-only timing leaks are below the harness's resolution and are an explicit assumption.

**Verifier qualification (C4).** A verifier is a component and is qualified like one:
- **exactness:** exact integer or rational arithmetic only. Floating point is allowed only inside an interval verifier with outward rounding;
- **mutation sensitivity:** single-node mutations of an accepted derivation that change its meaning must be rejected;
- **extreme values:** correct derivations are accepted at inputs up to $\pm10^{12}$ and at powers that cross $2^{63}$ and $2^{64}$;
- **independence:** the verifier shares no code path with the search that produced the candidate, other than the expression type.

Refinement obeys the same rule: residuals that drive repair are computed against the public specification only (Section 2.6).

Learning signals obey non-interference: acceptance results from completed training tasks may train models; results from evaluation tasks may not.

## 5. Reusable procedures

Pipeline: extraction from an accepted derivation → generalization to typed parameters → contract → qualification by a sound rule (exact identity for exact procedures; statistics alone cannot qualify an exact procedure; a cache is not a procedure) → measured cost-benefit → probation → promotion or retirement. Procedures are tested on unseen inputs. A procedure with an exact inverse contributes a decomposition step.

## 6. Components (S7)

Components are indexed by the state component of Section 2.1 that they implement. Rows marked *policy* are procedures that act on $s$ rather than parts of it. The status column is the per-component view of the roadmap; Section 12 gives the order and the exit criteria.

| State | Component | Classical name | Code | Tests | Status |
|---|---|---|---|---|---|
| $M$ | exact polynomial values and certificates | exact arithmetic | `synth` polynomials, `core.py` blocks | C, P | default |
| $M$ | exact verifier | independent checker | `synth.verify` | V | default, qualified (C4) |
| $\mathcal L$ | procedure library | — | `library.py` | C, P | built; not yet connected to the search (11.7) |
| $\mathcal D$ | inverse steps | backward chaining / goal regression | `synth.Constructor` | C, P | default |
| $\mathcal D$ | factorization subgoals | AND-node decomposition | `Constructor('C')` | C, P | **default (C1)** |
| $\mathcal D$ | iterative deepening, ancestor cycle check | IDA*-style AND-OR search | `Constructor.run` | C | default |
| $\mathcal D$ | forward table join | bidirectional search | `Constructor('D')` | C | optional; refuted as stronger (R8b) |
| $\mathcal D$ | additive-split proposers, residual extension | defect correction | — | P (before use) | 11.3, experimental |
| $\mathcal D$ | localized repair | large neighborhood search | — | P (before use) | 11.4, experimental |
| $\mathcal D$ | constraint graph $G_c$ and coupled revision | block search over a constraint graph | — | — | 11.5, deferred |
| $\mathcal P$ | failure memo (nogoods) | memoization | `Constructor.fail` | C | default |
| $\mathcal P$ | stored alternatives (goods) | memoization, truth maintenance | — | C, L (memory) | 11.4, experimental |
| $\mathcal R$ | budget reservations and settlement | resource accounting | `runtime.py` | C, L (conservation) | default |
| $\mathcal R$ | event ledger: provisional and settled charges, failure cost (S2, S18, S20) | cost accounting | `uca/ledger.py` | C (conservation) | built; not yet wired into the search |
| $\mathcal R$ | per-task rows (wall, CPU, optional peak allocation), memory ceiling, resume | experiment ledger | `uca/lab/runner.py` | L | default (C5) |
| policy | S3 admission and S20 failure cost on rows | decision rule | `uca/lab/analysis.py` (`admit`, `J`) | L | built |
| $\theta$ | learned candidate ordering | learned heuristic | `synth.Ranker` | L (gates) | **not admitted (C2)** |
| $\theta$ | learned remaining-cost estimate | learned value function | — | L, B | 11.8; ordering and expected-value use only (A1) |
| policy | heuristic candidate ordering | fixed best-first heuristic | `order='heuristic'` | C | **default** |
| policy | structural lower bounds (S21) | admissible heuristic | `uca/bounds.py`; `Constructor(bound=True)` | B | built (11.1); exit test passes, comparison descriptive |
| policy | exhaustive reference solver | ground-truth optimum | `uca/reference.py` | V, B | built (10.2) |
| policy | bottom-up enumeration with value dedup | enumerative synthesis | `synth.forward_search` | C | baseline only |
| $M$ | typed blocks, overlays, atomic publish | optimistic concurrency control | `core.py` | C | default |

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
   - **for every added component, the strongest matched alternative on the same search** (S3, generalizing C6);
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
- **Every operation is charged exactly once (A3), by the ledger schema of Section 2.2 (S2).**
- **Refinement and its residuals read only the public specification (A5).**

## 9. Evidence ledger

The structural changes S1–S16 make no new measurements, so they have no rows here.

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
2. **Transferable metareasoning.** Does a learned estimate of remaining cost transfer across domains and decomposition shapes, and pay for itself against a matched heuristic? *Status: learned ordering did not (C2); learned bounds for stopping are untested (A1).*
3. **Certificate-preserving synthesis.** Can the system discover, compose and retain procedures with sound guarantees while lowering lifecycle cost? *Status: procedures qualify and pay in rev6's setting; not yet connected to the current search (11.7).*
4. **Construction versus refinement.** Does the refinement operator (Section 2.6), with stored alternatives, cost less than reconstruction at matched coverage, once retention and revalidation are charged (S3)? *Status: untested; phase 11.4.*

Each question is falsified by its own measurement.

## 11. Relation to existing fields

Bilevel optimization; optimal stopping; large neighborhood search; defect correction; truth maintenance; constraint graphs; rational metareasoning; enumerative and deductive program synthesis; AND-OR search; IDA*; equality saturation; abstract interpretation; proof-carrying code; algorithm selection; continual learning; information-flow security; mutation testing. Any contribution lies in a measured integration and is claimed only after a literature review.

## 12. Open work, in order (R7)

Done: phase 10.1, the R8b replay (INT passes; LEARN fails under the op budget; learned ordering loses to the matched heuristic). Phase 10.2, the exhaustive reference solver (exact optima to 7 ops; the generator's op count exceeds the optimum on 24–62% of tasks by topology; returned derivations are 91–100% optimal). The four-channel non-interference harness with positive controls (Section 4).

| Phase | Work | Exit criterion |
|---|---|---|
| 11.1 | Structural lower bounds (S5), including additive-operation bounds | zero layer-B admissibility violations against the reference optima |
| 11.2 | Dominance-terminated search | lower total cost (objective ii) at matched coverage |
| 11.3 | Additive-split proposers and residual extension (Sections 2.5, 2.6) | higher coverage on balanced depth-3 trees than the 10.1 factorization arm, preregistered |
| 11.4 | **Refinement experiment R11** (below) | the S3 admission rule, refinement instance, preregistered |
| 11.5 | Coupled-constraint benchmark (multi-output programs or polynomial systems) and coupled revision | coupled revision beats independent repair on it |
| 11.6 | Joint decomposition and representation | improvement over independent selection (research question 1) |
| 11.7 | Procedure library connected to the search, as cross-task stored alternatives | positive lifecycle economics, adaptation cost included |
| 11.8 | Learned cost estimation | beats the strongest matched heuristic (A1 limits its use) |
| 11.9 | Cross-domain evaluation | transfer beyond polynomial construction |

**Experiment R11 (phase 11.4), to be preregistered after 11.3.** Polynomial benchmark, R8b generator, held-out topologies, with the hard balanced depth-3 tasks reported separately. No learned component.

| Arm | Method |
|---|---|
| A | revision 10 default: backward chaining, factorization, heuristic ordering |
| B | A + deterministic additive decomposition (11.3) |
| C | B + stored alternatives in $\mathcal P$ |
| D | B + localized repair |
| E | B + stored alternatives + localized repair |
| F | exhaustive reference optimum, where tractable |

Measured per task: which refinement instance produced the solution (localized repair or residual extension); coverage, exactness, returned cost against $V^\star$, checks, wall time, peak memory, reused intermediates, repair cost, retention cost and revalidation cost. Gates: C, D and E each against B under the S3 admission rule (refinement instance), plus INT (zero verifier failures). Each gate function gets a layer-L test before registration.

**Repairability (descriptive, with R11).** Refinement is never undefined in the trivial sense: the root hole and the additive residual extension always have a requirement. The real question is whether some context is cheaper than reconstruction. For each task the default search fails, on goals within the reference solver's range, record: the least $V^\star(\rho)$ over proper contexts (subtree holes and residual extensions from the failed attempt's partial derivations), compared with $V^\star(G)$; and the fraction of failures with a context where $V^\star(\rho)+\mathrm{cost}(\text{kept part})<V^\star(G)$ does not hold, meaning no repair can beat rebuilding. This measures the ceiling on what refinement can win, before arms C–E are compared.

Each phase has its own preregistration, and its acceptance and gate functions get layer-L tests before registration.

Deferred: consumer integration (including BrainOS); distributed decision-making; structural self-modification of the learner; general theorem proving; novelty claims.

## 13. Test architecture

Tests are organized by what they protect, not by the revision that introduced them. Six layers:

| Layer | Folder | Purpose | Runs |
|---|---|---|---|
| **C — contracts** | `tests/contracts/` | One folder per spec section: integrity (Section 8), certificates (Section 3), verification (Section 4), search (Section 2), procedures (Section 5). Deterministic unit tests of stated properties | every change |
| **P — properties** | `tests/properties/` | Randomized soundness via Hypothesis: every decomposition step's reconstruction reproduces its goal; every accepted derivation is an exact identity; the verifier agrees with exact identity on random derivations | every change |
| **V — verifier qualification** | `tests/contracts/verification/` | Mutation sensitivity, extreme values, exactness, positive controls for non-interference (Section 4) | every change |
| **B — bounds** (S6) | `tests/contracts/bounds/` | Admissibility of every bound that may prune: $\underline L\le V^\star$ on every goal the reference solver enumerates, under each cost model, and with each loaded procedure's declared degree gain. Built: `test_degree_bounds.py`, `test_bound_composition.py`, `test_search_pruning.py` | every change |
| **L — lab harness** | `tests/lab/` | The experiment runner and analysis: rows written and resumable; acceptance definition; gate functions on synthetic rows with known answers; memory ceiling respected | every change |
| **X — experiments** | `experiments/` | Preregistered runs only; read their code hash from the preregistration | once per preregistration |

External conformance probes (`conformance/`) stay separate and read-only.

**Rules.**
- A gate function or acceptance function used by a preregistration must have a layer-L test before registration.
- Every new decomposition step needs a layer-P reconstruction property before it enters a search.
- Every verifier needs layer-V tests before its results count.
- Every bound needs a layer-B admissibility test before it may prune, and every library procedure needs a checked degree-gain declaration before it is loaded into a bounded search (S5).
- Every harness that claims to detect a failure needs a positive control that it detects.
- A bug found in an experiment becomes a regression test in the layer that should have caught it.

**Required additions (A7)**, each landing before the phase that depends on it:
- **Differential:** the verifier and the reference solver are checked against an independent implementation (sympy `expand`, brute-force evaluation).
- **Exhaustive optimality:** on a domain small enough to enumerate, the reference solver's costs are minimal (10.2).
- **Accounting conservation:** the ledger schema charges each event once; charged totals equal the sum of logged events (A3, S2).
- **Bound composition (layer B, S13):** for every pair of bounds used together and every enumerated goal, the composed bound is $\le V^\star$.
- **Risk accounting (layer L, S14):** a synthetic run fed a deliberately biased statistical bound shows an unsound-prune rate of at most $\sum_e\alpha_e$, within sampling error.
- **Bound admissibility (layer B):** $\underline L\le V^\star$ on every enumerated goal, from the initial state and from intermediate states whose $M$ holds enumerated values, under tree and straight-line cost, including zero, constant and cancelling goals, and with library procedures loaded (S5, S20, 11.1).
- **Refinement (S4), before phases 11.3 and 11.4:** the single layer-P property of Section 2.6: for every context with $\mathrm{Inv}\ne\bot$ and every value meeting the hole's requirement, $\mathrm{poly}(C[y])=G$, nodes off the hole-to-root path keep identity, value and certificate (including shared DAG nodes), and revalidation touches exactly that path. Contexts with a non-exact inverse step return $\bot$. In addition, the store's memory is included in logged peak memory, and no entry stays usable after $\mathcal A$ or $\mathcal L$ changes, and none survives the task (S8).
- **Metamorphic:** coverage and costs are invariant under input renaming, operand permutation and equivalent representations of the goal.

**Bugs these layers have already caught.** While being written, layer L found that the runner merged a new row into a torn final line, losing both rows; it is fixed. Layer P found that a test, not the code, wrongly required division of the zero polynomial.

---

## Appendix A. Former names

Full mappings for revisions 4–8 are in the archived revision 10. Only the names still used by code, tests or archived reports are kept here.

| Former name | Revision 11 |
|---|---|
| Obligation, placeholder (`placeholder.py`) | subgoal |
| Fabric, units, F0/F1 (`fabric*.py`) | learned model, $\theta$ |
| Goal-blind / goal-aware verification | non-interfering step verification |
| Ratchet | regression guard |
| Ω = (T, H, M, S, R) | the state $s=(\Sigma,\sigma)$ (Section 2.1) |
| Persistent candidate domains; selective reopening; constraint residuals; block revision (sequence-refinement design) | stored alternatives in $\mathcal P$; refinement contexts; per-constraint residuals; coupled revision (Section 2.6) |
