# Unified Computational Architecture

**Revision:** 8 (LIVING DRAFT, opened 2026-12-09; sections marked *pending* change as results land). Theme: relational computational construction.  
**Status:** Proposed architecture. UCA-Core and UCA-Runtime contracts have a passing reference implementation (`uca-tests/`). UCA-Fabric has safety evidence and a toy-scale learnability result. Coordination, development and cumulative competence are unqualified.  
**Scope:** A standalone computational architecture. No consumer system (including BrainOS) shapes its requirements; consumers may adopt it once it earns that through evidence.

## 0. Identity, hypotheses and organization

**UCA is an adaptive computational architecture in which mathematical objects, computational procedures, representations and structural organization are jointly subject to learning and optimization under independently enforced semantic and resource constraints.**

Central question: can a population of adaptive computational units learn to construct, coordinate, optimize and retain useful computations more effectively than fixed or separately optimized architectures?

| Hypothesis | Question | Gate (Section 40) |
|---|---|---|
| H1 Adaptive computation | Can the system learn to perform computations efficiently? | Phase 3, Phase 5 |
| H2 Distributed computation | Does distributed adaptive organization improve competence? *Rev7: not at tested scale; narrowed to conditions where distribution could win (Section 53).* | Phase 4, narrowed |
| H3 Structural plasticity | Can the system discover better internal organizations? | Phases 6–7 |
| H4 Cumulative competence | Do discovered procedures improve later learning or execution? | Phase 8 |
| H5 Endogenous task formation | Does a dynamically constructed task graph beat a static one at matched correctness, information and budget? | after Phase 4 (Section 42) |

Each hypothesis is falsifiable on its own. A failure of H2 leaves H1 standing; a failure of the fabric leaves the runtime standing. No hypothesis depends on motivation, biological analogy, consciousness or general-intelligence claims.

| Component | Responsibility | Sections |
|---|---|---|
| UCA-Core | Mathematical semantics, typed objects, measures, representations, error algebra | 1–9, 15 |
| UCA-Runtime | Execution, transactions, goal-blind verification, resource enforcement, termination | 10, 12, 14, 18 |
| UCA-Fabric | Adaptive units, communication, candidate generation, proposal selection | 20–29 |
| UCA-Development | Procedure formation, consolidation, structural adaptation | 11, 30–33 |
| UCA-Lab | Learning stages, benchmarks, controls, metrics, preregistration, roadmap | 13, 16, 34–41 |

These are logical boundaries, not processes or repositories. The fabric is replaceable: any adaptive mechanism that implements the Section 20 interface may run on the same runtime without modifying it. Governance (Runtime) spans all layers and must never be the hidden source of measured competence.

Three kinds of computation are kept separate, each with its own transition semantics, accounting, adaptation mechanism, failure behavior and controls:

| Kind | Transition | Timescale | Adapted by |
|---|---|---|---|
| Continuous | $H_{t+1}=F_\Theta(H_t,X_t,D_t,G_t)$ | fast | gradient or distillation on $\Theta$ |
| Discrete mathematical | $M_{t+1}=\operatorname{Commit}_\Gamma(M_t,\mathcal T_{A_t}(M_t))$ | intermediate | none (semantics fixed); selection is learned |
| Structural | $S_{k+1}=\operatorname{Qualify}(S_k,\Delta S_k)$ | slow, at adaptation boundaries | Section 31 |

The structural equation is shorthand for Sections 30–33. Differentiability is a property of some components, never a requirement of the architecture.

**Evidence-first revision rule (standing).** Any part of this document, including the formal foundation (Section 57), the hypotheses, the components and the core mathematics, may be rewritten when discrete experimental evidence contradicts it. No section is protected because of how much work went into it. Only two things are fixed in advance: preregistered thresholds for a given run, which change only through a new preregistration, and the integrity invariants of Section 18. When evidence and the design disagree, the design changes, and the change log records which result caused it.

### 0.-1 Changes from revision 7 (living)

| # | Change | Evidence | Status |
|---|---|---|---|
| U1 | Central relational policy is the default fabric; distribution becomes a configuration (Section 53) | Rev7 sealed: central relational 0.81–0.87 vs distributed 0.69–0.87 | adopted |
| U2 | Goal-directed obligation construction by exact inversion becomes a UCA-Core operation (Section 51) | Chains depth 2–4: 100% found; 7 / 65 / 520 checks vs 177 / ~97k / infeasible forward | adopted, sealed qualification pending |
| U3 | Dispatch order extended: exact construction → qualified procedures → learned proposals only for non-invertible choices (Section 52) | Learned inference (~0.6 ms) costs more than all of depth-2 search (~0.3 ms) | adopted |
| U4 | Learning's target changes from "pick the operation" to "propose non-invertible splits and rank steps" (Section 52) | Backward construction covers 88.6% of balanced trees; the remainder needs composite splits | pending experiments |
| U5 | Construction benchmark ladder B1–B7; rev7's task kept as a regression suite (Section 54) | Rev7 routing reference = 1.00: the B1 task supplies its own route | adopted |
| U7 | Formal foundation: least admissible computation plus obligation transformation with reconstruction (Section 57) | Reviewed; instantiated by `uca/synth.py` | adopted |
| U6 | Rev8 gates R8-B4 / R8-REP / R8-ECON (Section 55) | Sealed: all three fail; backward construction 100% at 30× enumeration speed (exploratory) | read |

### 0.0 Changes from revision 6

| # | Change | Evidence |
|---|---|---|
| T1 | Protocol: train / validation / sealed-test split; validation-only selection; single-shot metric primary (Section 48) | Rev6 success was partly pass@k over a guess schedule (0.37 at 2 steps → 0.73 at 6) |
| T2 | Training-signal convention: distillation labels must satisfy declared obligation contracts (Section 47) | 75/176 training situations had conflicting equivalent labels; fixing them took in-distribution success from 0.75 to 1.0 |
| T3 | Encoder requirement: factorized, relational unit encoding and token messages (Section 21 amended) | GRU messages memorized combinations (1.0 in-distribution, ≈0 on validation); token encoder 0.39–0.72 |
| T4 | Interchangeable arbitration policies; fixed order kept as a control (Section 43) | Implemented, tests pass |
| T5 | Four-state model $\Omega=(T,H,M,S)$ and UCA-Task contracts; implementation deferred (Section 42) | Specification only |
| T6 | Qualification classes propagate with objects (Section 45) | Specification only |
| T7 | Attribution levels A0–A5 with attribution charged to budget (Section 46) | A5 (exhaustive single-unit) implemented |
| T8 | Bounded participation relation replaces exclusive ownership as a later configuration (Section 44) | Specification only; exclusive binding stays the baseline |
| T9 | Central baselines C1 (MLP), C2 (relational), C3 (recurrent) are mandatory for any H2 claim (Section 37 amended) | Implemented C1, C2; C3 = rev6 control |

### 0.1 Changes from revision 5

| # | Change | Status of evidence |
|---|---|---|
| S1 | Decoupled from BrainOS; Part II rewritten as UCA-Fabric; components and hypotheses explicit | Editorial |
| S2 | Rev5 R1–R9 retained unchanged and carried as regression tests | Implemented, tests pass |
| S3 | Concurrency (read and write conflicts), aggregate parallel budgets, activation/RNG behavior on rejection, empty neighborhoods, deterministic replay (Sections 23–26) | Implemented, tests pass |
| S4 | Generic type-directed candidate generator with independent metrics (Section 27) | Implemented, measured |
| S5 | Staged learning framework L0–L6 and distributed credit assignment (Sections 34–35) | L0–L2 and counterfactual attribution implemented |
| S6 | Placeholders as computational obligations with binding and recruitment rules (Section 28) | Specified; binding implemented for slot units |
| S7 | Procedure formation pipeline with memorization-vs-generalization tests (Section 30) | Implemented at expression scale |
| S8 | Mandatory controls expanded (no communication, shuffled messages, central controller, oracle bound) (Section 37) | Implemented for the coordination benchmark |
| S9 | Preregistered acceptance thresholds (Section 39) and a ten-phase roadmap replacing rev5's (Section 40) | Thresholds fixed before rev6 runs |
| S10 | Rev5 report denominator discrepancy fixed: safety and control runs both use 200 uniform-proposer trials | Fixed |

### 0.2 Carried from revision 5 (Sections 6–16)

| # | Section | Change | Evidence |
|---|---|---|---|
| R1 | 15 | Erratum: the residue mod 8 *does* determine $(3X+5)\bmod 24$; the cautionary example now uses $(5X+5)\bmod24$ | Pushforward equality test |
| R2 | 9 | Reweighting TV constant tightened from $2g_{max}/g_{min}$ to $g_{max}/\mu(g)\le g_{max}/g_{min}$, with proof | 200k adversarial draws, 0 violations; proof in 9 |
| R3 | 9, 15 | Iterative refinement is a declared operation with a contraction certificate | Certification 0% → 99–100% with refinement; 0 wrong decisions |
| R4 | 8 | A representation change is committed only on certified strict improvement; ties keep the current representation | External probe reported a "winner" equal to baseline |
| R5 | 6, 10, 16 | Every cost carries a provenance label (`declared` or `measured`); declared models must be conservative and spot-checked | Model vs measured break-even differed 2.5× |
| R6 | 10 | Enforcement tiers (`enforced`, `bounded`, `cooperative`, `measured`); hard-cap claims only at `enforced` | External tools mixed tiers |
| R7 | 12 | Efficiency ratchet: an accepted measured cost becomes the next reference; regression past tolerance is rejected | External ratchet probe 3/3 |
| R8 | 7, 16 | Selection overhead must be justified per decision; qualified cost models dispatch before the learned policy | Learned policy lost 13% on cheap tasks purely to inference cost |
| R9 | 10, 16, 22 | Verification is goal-blind; goal satisfaction is checked only at terminal acceptance; uniform-random proposer control is mandatory | Random proposers matched untrained units under a goal-aware verifier |

# Part I — UCA-Core and UCA-Runtime

## 1. Architectural definition

A computational system in which mathematical values, measures, representations, executable procedures, and proof objects are first-class typed objects. A shared learned policy selects transformations over these objects and their organization to minimize task loss and total computational cost under independently enforced semantic, resource, and error constraints.

Mathematical execution, representation conversion, information reduction, procedure construction, and data placement are instances of a common transformation interface. No fixed sequence of these operations is required. Specialized kernels are permitted, but must expose compatible semantics and compositional contracts.

The research hypothesis is that joint selection and composition across object types can outperform separately optimized components at matched correctness and coverage, including all selection, conversion, verification, and learning costs. This hypothesis is not established.

## 2. Typed object model

Let

$$\mathcal O=\mathcal V\sqcup\mathcal P\sqcup\mathcal R\sqcup\mathcal C\sqcup\mathcal M.$$

| Object family | Contents |
|---|---|
| $\mathcal V$ | Scalars, vectors, matrices, tensors, symbolic expressions, references |
| $\mathcal P$ | Primitive operations, typed procedure graphs, compositions |
| $\mathcal R$ | Explicit, sparse, factored, parametric, symbolic, graph, algebraic and hybrid representations |
| $\mathcal C$ | Constraints, invariants, proof obligations, certificates |
| $\mathcal M$ | Mathematical measures and separately tagged search distributions |

The disjoint union denotes tagged runtime categories, not a claim that their mathematical meanings cannot overlap. Every object has a type, stable identity, version, denotation where applicable, and access contract. References are validated against identity and version. Types specify domains, shapes, precision and supported operations; fixed-width integers and exact arbitrary-precision integers are distinct types.

An executable workspace is $W=(S,A,g_W,H_W)$, where $S$ is typed storage, $A$ active references, $g_W$ a versioned reference to the global objective $G_t$ or an authorized subgoal derived from it, and $H_W$ relevant execution metadata. Subgoal contracts must imply their declared contribution to $G_t$; they cannot replace global acceptance criteria. Procedure graphs use typed edges, explicit dependencies and declared effects. Loops and recursion require explicit control and resource limits.

## 3. System state

**Canonical model (rev7).** The complete state is
$$\Omega_t=(T_t,H_t,M_t,S_t,R_t)$$
with one owner per field. $T$: task and obligation state. $H$: neural activations and learned parameters. $M$: mathematical objects, representations and evidence. $S$: computational topology and the qualified procedure organization. $R$: the runtime's own state, meaning resource ledger, reservations, transaction metadata and telemetry. $R$ is not an adaptive component, and a rejected attempt may leave $M$ unchanged while changing $R$. Part I uses the runtime projection $\mathcal X_t=(M_t,R_t)$ with the fields below. Other states are referenced, not duplicated: objectives and acceptance criteria $G_t$ are owned by $T$, the library $\mathcal L_t$ by $S$, and policy parameters $\theta_t$ by $H$; $M$ holds references to them.

$$\mathcal X_t=(M_t,R_t),$$

$$M_t=(r_t,\mathcal L_t,\Gamma_t,E_t,\rho_t,G_t,\mathcal B_t),\qquad R_t=(B_t,\theta_t,J_t).$$

| Field | Meaning |
|---|---|
| $r_t$ | Active representation of the computational workspace or measure |
| $\mathcal L_t$ | Versioned qualified procedure library |
| $\Gamma_t$ | Semantic constraints, permissions and proof obligations |
| $E_t$ | Composable error certificates |
| $\rho_t$ | Provenance, dependencies and recoverability |
| $G_t$ | Objective and output acceptance criteria |
| $\mathcal B_t$ | Committed block graph, bindings and structural organization |
| $B_t$ | Remaining resource budget |
| $\theta_t$ | Learned policy parameters |
| $J_t$ | Execution accounting, attempts and telemetry |

The block graph implements the logical objects referenced by the other fields; it is not an independent duplicate source of mathematical truth. Physical allocator state, temporary buffers and resource counters are runtime accounting, not rollbackable mathematical state. Episode mode and snapshot rules are defined in Section 11. Objectives and hard constraints cannot be weakened by the policy.

## 4. Mathematical semantics and uncertainty

A representation has a denotation $\mu_t=\llbracket r_t\rrbracket\in\operatorname{Prob}(\mathcal W)$. Deterministic execution is the special case $\mu_t=\delta_{W_t}$; implementations need not allocate a distribution object for a point mass.

Distinguish mathematical uncertainty $\mu^{\mathrm{data}}$ from computational uncertainty $q^{\mathrm{search}}\in\operatorname{Prob}(\mathcal H_{\mathrm{search}})$ over candidate histories or procedures. A joint planning representation may be $\xi(dh,dW)=q(dh)\mu_h(dW)$. Search weights are not mathematical probabilities. Choosing a faster algorithm must not alter the target mathematical distribution.

Supported semantic operations include:

- Deterministic pushforward: $\mu'=(F_a)_\#\mu$.
- Stochastic transport: $\mu'=K_a\mu$, for a declared mathematical kernel.
- Planning branching: $K_\theta(W,D)=\sum_a\pi_\theta(a\mid W)\mathbf1_D(F_a(W))$, acting on search hypotheses, not silently on data uncertainty.
- Reweighting: $\mathcal R_g(\mu)(dW)=g(W)\mu(dW)/\int g\,d\mu$, requiring nonnegative weights and a finite positive normalizer. Conditioning and heuristic search weighting have distinct contracts.
- Representation conversion: $r'=\mathcal C_a(r)$, with exact denotation preservation or certified approximation.

Branching is implemented by finite enumeration, particles, symbolic structure or another explicitly supported representation. Exact compact transport is possible where closure holds; otherwise use an admissible conversion, certified approximation or fallback. No infinite branch materialization is assumed.

## 5. Structured storage and data flow

### 5.1 Blocks and descriptors (illustrative encoding)

Separate fixed-width metadata from variable-size mathematical payloads. A logical block is $b=(id,version,type,flags,shape,handle,metadata)$. Descriptors support inexpensive routing and filtering without decoding entire payloads.

An illustrative 16-byte descriptor (not a required ABI):

| Field | Bits |
|---|---:|
| Type tag | 8 |
| Structural flags | 8 |
| Shape/representation index | 16 |
| Payload handle | 64 |
| Metadata index | 32 |
| Total | 128 |

The example permits at most $2^{32}$ metadata index codes (fewer usable entries if codes are reserved); handles are opaque, not raw addresses. Identity, generation, full shape, permissions, proof references and provenance may reside in validated handle/metadata tables. Use aligned words, arena allocation, register-like active slots and structure-of-arrays descriptor storage where measured beneficial. Variable-size payloads preserve exact arithmetic and complex mathematical objects. No fixed word width limits mathematical expressiveness.

### 5.2 Bitwise filtering

For object flags $f_b$, required mask $m_a^+$ and forbidden mask $m_a^-$:

$$\operatorname{Eligible}(b,a)=[(f_b\land m_a^+)=m_a^+]\land[(f_b\land m_a^-)=0].$$

Flags can summarize exactness, sparsity, representation family, resolution and certificate availability. They are trusted runtime-derived summaries, not policy assertions. Eligibility is a cheap necessary check, not a proof of semantic validity or authority. Unknown properties require further checking; use a known-property mask alongside value flags so unknown is not confused with false. On dependency or object mutation, affected summaries and certificate applicability must be cleared or recomputed atomically with publication, before any subsequent candidate generation. Readers validate snapshot versions.

### 5.3 Protected regions and ownership

| Logical region | Contract |
|---|---|
| Immutable | Original inputs, constants and evidence; no unauthorized writes |
| Committed | Verified bindings and mathematical state |
| Working | Scoped intermediate objects |
| Speculative | Isolated candidate writes and branches |
| Reserved | Typed unresolved slots with obligations |
| Persistent | Qualified procedures and reusable certificates |

These are logical protection classes, not necessarily physical memory partitions. Runtime-enforced capabilities control read, write, resolve, execute and promote authority. Flags alone never grant permission. Use immutable references, copy-on-write overlays and atomic publication of verified bindings. External effects are prohibited during speculation unless a separately authorized effect protocol exists.

### 5.4 Typed protected placeholders

A placeholder is $h=(id,\tau,P,Q,D_h,b_h,\sigma_h)$: identity, expected type, preconditions, required postconditions, dependencies, allocated resource limit and resolution status. The slot limit $b_h$ is distinct from action allocation $b_a$ and remaining episode budget $B_t$; all slot work is charged to the episode ledger and cannot exceed either applicable limit.

Lifecycle: `RESERVED -> RESOLVING -> CANDIDATE -> VERIFIED -> RESOLVED`; failed candidates may return to `RESERVED` or become `FAILED`. Only the runtime can publish a verified binding. Resolution cannot weaken the original obligation. Unresolved slots may participate in symbolic transformations whose contracts explicitly permit them, but cannot be read as concrete values. A failed resolver may return the slot to `RESERVED` if a different admissible resolver and retry budget exist. `FAILED` is terminal for that slot version: concrete dependents become `BLOCKED`, not automatically failed; independent branches continue. A dependent with an alternative valid dependency binding may resume after verification. Otherwise propagate `BLOCKED` transitively and mark the branch failed when no resolver remains. Symbolic dependents may proceed only under contracts that do not require the missing value. Reopening a failed slot requires a new version and invalidation of dependent evidence.

Reject dependency cycles by default. Explicit recursive or fixed-point regions must declare initialization, iteration semantics, a finite iteration/resource cap, and a certified termination or acceptance condition (e.g., a well-founded decreasing rank, finite-height monotone lattice, or contraction with residual bound). At the cap, publish only a certified acceptable result; otherwise reject the overlay and block the dependent branch. No unresolved cycle may remain indefinitely runnable.

Placeholders allow the system to represent required results, missing procedures and proof obligations before their construction is known. A placeholder for a procedure solving $Ax=b$, for example, can declare input/output types and residual requirements without specifying the solver.

### 5.5 Dependency-driven execution

The committed block graph is $\mathcal B_t=(N_t,D_t,\kappa_t,\chi_t)$ where $N_t$ contains typed nodes, $D_t$ contains versioned dependency edges, $\kappa_t$ maps nodes to runtime-enforced capability bindings, and $\chi_t$ maps nodes to logical placement and routing metadata. The action field $\eta_a$ proposes changes to $\chi_t$; it does not grant capabilities. Ready operations have resolved required operands, or explicitly support symbolic unresolved operands.

Small regions may summarize dependencies using bitsets:

$$d_{out}=\bigvee_i d_i,\qquad \operatorname{Affected}(b,i)=[(d_b\land d_i)\ne0].$$

Use conservative dependency summaries for filtering and full versioned dependency graphs for invalidation, proof applicability and recovery. Larger regions may use sparse sets or compressed bitmaps. Dependency union may overapproximate semantic dependence; it must not omit required dependencies. Charge conservative extra invalidations and recomputation to the ledger; report their frequency.

Independent operations may execute in parallel when effects and resource allocations permit; commitment must preserve the declared dependency and transaction semantics. Placement, locality, batching, deferred evaluation and selective recomputation are optimization opportunities, not changes to mathematical meaning.

### 5.6 Instruction encoding (illustrative encoding)

An optional compact 64-bit base instruction can use opcode (8), mode (4), source A (12), source B (12), destination (12), flags (16). Operands refer to scoped validated handles; extension records support arbitrary arity, large indexes and newly qualified procedures. The canonical instruction is a typed descriptor, not a fixed binary opcode. Encoding is an implementation choice to benchmark.

## 6. Unified transformations

Every operation has a typed signature, mathematical effect, preconditions, postconditions, effect/ownership contract, supported representations, cost model and verification requirements.

$$\mathcal T_a(M_t;R_t)\rightarrow(\widehat M_{t+1},\Delta_a,V_a),\qquad \Delta_a=(c_a,\Phi_a,\epsilon_a,\rho_a).$$

Here $c_a$ is measured transformation-only cost (not the full attempt cost $c_t$ in Section 10), $\Phi_a$ the error propagation rule, $\epsilon_a$ newly introduced error, $\rho_a$ provenance delta, and $V_a$ candidate evidence. Actual accounting is measured independently of policy claims.

**Cost provenance (R5).** Every cost value is tagged `declared` (a model evaluated from descriptors before execution) or `measured` (instrumented after execution). Declared models may rank candidates and size reservations; they may not settle the ledger, establish break-even, or support efficiency claims. A declared model used for selection must be conservative for the quantity it bounds or carry a reported calibration ratio against measured cost on the same benchmark family; a ratio outside its declared tolerance disqualifies the model for that family until recalibrated.

Operation families include arithmetic, projection, substitution, composition, transport, aggregation, reweighting, factorization, rewriting, conversion, reduction, refinement, allocation, reservation, resolution, retrieval, routing, verification, qualification and termination.

Composition $b\circ a$ is admissible when types, pre/postconditions, effects, ownership and error contracts compose. Its mathematical effect is sequential composition; the runtime must additionally combine evidence and account for all costs. For compatible error domains:

$$E_{b\circ a}\preceq\Phi_b(\Phi_a(E)+\epsilon_a)+\epsilon_b.$$

A composed procedure is a first-class executable graph using the same primitives and contracts, not a separately authored solver. Optimized fused kernels require evidence of equivalence to their declared composition.

## 7. Learned control and bounded candidate generation

An action is $a=(o,u,v,b_a,\eta_a)$: operation, arguments, representation target, resource allocation and optional placement/routing decision. Representation and placement may be unchanged. Composite choices must expose their suboperations and costs.

Generate a finite candidate set $\mathcal A_t=\operatorname{Generate}(\mathcal X_t,k_t)$ with candidate-count cap $k_t$ and a separate enforced generation/selection resource reservation (Section 10). Stop enumeration normally at the count or cooperative resource limit; truncation is not an execution failure. Unmaterialized candidates incur no rejected-work charge. An unexpected generation cap violation cancels generation and records `CAP_EXCEEDED`. Filter by readiness, type, bit masks, capabilities, preconditions and budget. Unknown preconditions can generate verification actions rather than authorize execution.

$$s_a=f_\theta(\operatorname{Encode}(\mathcal X_t),\operatorname{Encode}(a)),\qquad \pi_\theta(a\mid\mathcal X_t,\mathcal A_t^{valid})=\frac{e^{s_a/T}}{\sum_{b\in\mathcal A_t^{valid}}e^{s_b/T}},\quad a\in\mathcal A_t^{valid}.$$

Define $\mathcal A_t^{valid}=\{a\in\mathcal A_t:m_a=1\}$, where $m_a$ is the runtime legality mask. Actions outside this subset have probability zero. The policy distribution is normalized only over the legal subset of the generated set, never over the unrestricted action universe. Use positive temperature and handle an empty legal set through termination or fallback. Descriptor-conditioned scoring accommodates changing operation libraries without fixed output indexes. Generalization to new descriptors is an empirical question. Policy observations contain only information available at runtime, not hidden reference answers or test labels.

Account for selection under Sections 10 and 16.4. Index library entries by input/output type, representation, effects and scope. With $L$ active entries and $k_t$ candidate cap, the reference implementation may scan $O(L)$ descriptors; the indexed design targets $O(\log L+m+k_t)$ lookup/scoring work for an index bucket of size $m$, excluding descriptor encoding and semantic checks. Worst-case lookup remains linear; no sublinear guarantee is assumed. Cap scanned entries and charge index updates, archive retrieval and scoring. Index structure is deferred: a balanced tree typically costs $O(\log L)$ per single-key update, whereas hashing can have amortized constant-time updates and linear rebuilds. Measure actual insertion, removal, rebuild and archive retrieval costs, including multiple keys, and charge them once to lifecycle overhead. Publish index changes consistently with the library snapshot. Archive entries are excluded from ordinary scoring and require explicit bounded retrieval. Report candidate recall on finite reference sets and lookup cost versus library size. Initial placement and scheduling can be deterministic; learned placement is a later ablation.

**Selection overhead gate (R8).** Selection is itself a charged transformation. Dispatch proceeds in order: (1) if a qualified declared cost model decides the comparison with a certified margin, select by it; (2) if an upper bound on the achievable saving $S^{max}_t$ is available and $S^{max}_t\le c^{sel}_t$, take the default action without invoking the policy; (3) otherwise invoke the learned policy. Report, per benchmark family, how often each path is taken and the selection cost as a fraction of total cost. A learned policy that is better on decisions but worse on total cost has not passed.

## 8. Representation optimization and closure

The ideal objective is

$$r^*=\arg\min_{r\in\mathcal R_{adm}(\mu,G,\Gamma,E)}C_{total}(r).$$

Admissibility binds the candidate to the target denotation and declared decision/error scope. This is an optimization objective, not an oracle. The runtime evaluates bounded candidates through the same action space, with explicit representation target $v$ or a bounded policy-selected target. No separate uncharged optimizer exists.

**Strict improvement rule (R4).** A representation change is committed only when its certified total cost (conversion, verification, selection and expected downstream use, all at the same provenance level) is strictly lower than retaining the current representation for the declared horizon. A candidate that is merely the cheapest among proposals, or equal in cost to the current form, is not committed; reports must state the baseline alongside any "best candidate". Conversions that help, are neutral, and hurt must all appear in benchmarks (rev4 qualification: compact modular evaluation was 8× worse at $N=8$, neutral near $N=64$, and $3.4\times10^4$ better at $N=2\cdot10^6$).

Each operation declares representation closure as `closed`, `not closed`, or `unknown`. Execute directly when closure is established; otherwise convert, verify, approximate within scope, or fall back. Exact conversion preserves denotation. Lossy conversion requires a certificate and records recoverability. Temporary omission, reversible conversion and irreversible deletion are distinct operations.

## 9. Equivalence, error and decision preservation

Exact future-relevant equivalence requires equal observable results under all declared admissible continuations, including relevant effects and termination behavior. General equivalence is undecidable; use sound restricted rules, finite exhaustive checks or proofs. Quotient execution additionally requires compatibility with permitted transitions, including stochastic lumpability where relevant.

Approximate similarity is not an equivalence relation. For cluster anchor $z_C$, certify $\sup_{W\in C}d(W,z_C)\le\epsilon_C$; diameter is at most $2\epsilon_C$. When merging clusters around $z$, a valid new radius is

$$\epsilon_{new}=\max(\epsilon_A+d(z_A,z),\epsilon_B+d(z_B,z)).$$

For a metric, this is a conservative radius bound. Decision preservation requires a separate verified relationship between that metric and decision loss.

Error certificates compose via $E'\preceq\Phi_a(E)+\epsilon_a$ where the error domain supports that expression; otherwise use the operation-specific composition rule. Scalar Lipschitz case: $E'\le L_aE+\epsilon_a$. Numeric, measure, structural and decision errors may require distinct metrics. Valid refinement can decrease error; repeated lossy merges cannot reset it.

For fixed Markov transport, total variation is nonexpansive. For common weights bounded by $0<g_{min}\le g\le g_{max}$, normalized reweighting satisfies (R2)

$$\|\mathcal R_g\mu-\mathcal R_g\nu\|_{TV}\le\frac{g_{max}}{\mu(g)}\|\mu-\nu\|_{TV}\le\frac{g_{max}}{g_{min}}\|\mu-\nu\|_{TV},$$

with $\|\sigma\|_{TV}=\sup_A|\sigma(A)|$. *Proof.* Put $\sigma=\mu-\nu$. For any set $A$, $\mathcal R_g\mu(A)-\mathcal R_g\nu(A)=\sigma(h)/(\mu(g)\nu(g))$ with $h=g\,(\mathbf 1_A\,\nu(g)-\nu(g\mathbf 1_A))$. On $A$, $0\le h\le g_{max}\nu(g\mathbf 1_{A^c})$; off $A$, $-g_{max}\nu(g\mathbf 1_A)\le h\le0$; so $\operatorname{osc}(h)\le g_{max}\nu(g)$. Since $\sigma$ has zero total mass, $|\sigma(h)|\le\operatorname{osc}(h)\|\sigma\|_{TV}$. Divide. $\square$ The constant is approached as $g_{max}/g_{min}\to1$; rev4's $2g_{max}/g_{min}$ remains valid but is never needed. Adaptive changes to kernels or weights require additional error terms; the common-weight bound does not apply to different adaptive weights without such terms.

**Refinement as an operation (R3).** For a linear solve with approximate operator $\widehat A$ and certified $e_A\ge\|A-\widehat A\|_2$, iterative refinement $\widehat x\leftarrow\widehat x+\widehat A^{-1}(b-A\widehat x)$ is admissible when it carries the contraction certificate $\rho=e_A/\lambda_{min}(\widehat A)<1$ (each step reduces the error by at least $\rho$). After any number of steps the certified error is $\|x-\widehat x\|_2\le\|b-A\widehat x\|_2/m$ with the same certified $m\le\lambda_{min}(A)$, computed from the true-operator residual including rounding. Each step is charged one true-operator product plus one $\widehat A$ solve. The step cap is declared; at the cap, decide or abstain.

| Operation | Input error domain | Output bound / condition |
|---|---|---|
| Exact conversion or rational arithmetic | Exact | Zero, subject to exact execution |
| Fixed Markov transport | TV | Nonexpansive |
| Matrix-vector product | Operator norm and vector norm | $\|A-\widehat A\|\|x\|+\|\widehat A\|\|x-\widehat x\|$ |
| Fixed positive bounded reweighting (rev5) | TV | Multiply by $g_{max}/\mu(g)\le g_{max}/g_{min}$ |
| Linear solve | Operator perturbation and residual | $(r+e_A\|\widehat x\|_2)/m$, with certified $0<m\le\lambda_{min}(A)$; see Section 15 |
| Refined linear solve | True-operator residual | $\|b-A\widehat x\|_2/m$; requires $\rho=e_A/\lambda_{min}(\widehat A)<1$ for the refinement step |
| Decision threshold | Scalar interval | For strict greater-than, exact if lower endpoint exceeds threshold or upper endpoint is at most threshold (equality certifies false for strict greater-than) |
| Unsupported composition | Any | Unknown; no approximate commitment |

Maintain a registry of supported error-domain transitions; each benchmark declares required entries before execution. Unknown error-domain properties must remain unknown in the Section 5.2 known-property mask. Exact Phase 0–2 tasks require exact rules; approximate tasks with missing rules are unsupported until qualified.

For a declared loss family $\mathcal D_G$, require a certified upper bound on decision degradation $U^\Delta\le\epsilon_G$. A sufficient example for uniformly Lipschitz loss expectations is $|\mathbb E_\mu\ell-\mathbb E_\nu\ell|\le K W_1(\mu,\nu)$, under appropriate integrability; decision rules and optimization regret require their own scope and derivation. Consequential decisions may additionally require $U^{tail}\le B_{risk}$, using a declared tail metric such as CVaR. Empirical evidence must specify confidence, sampling assumptions and multiplicity/adaptive reuse controls. Evidence classes and their permitted claims are defined in Section 11.

Provenance records source versions, transformations, retained/discarded information, recovery routes and evidence dependencies. Refinement requires retained data, authorized retrieval or recomputation; irreversible loss cannot be recovered by assertion.

## 10. Verification and transactional execution

The independent verifier returns `valid`, `invalid` or `unknown`. It checks semantic contracts, permissions, candidate bindings, cumulative errors, invariants and evidence scope. Unknown does not authorize commitment.

**Goal-blind verification (R9).** The step verifier decides whether a transformation is *valid* (typed, semantically correct, within error and permission contracts). It must not decide whether the result is *useful for the objective*: it receives no information derived from the reference answer, the goal-satisfying binding, or membership in a target plan. Goal satisfaction is evaluated only by terminal acceptance (Section 12) and by explicitly declared subgoal contracts whose content is part of the task input. A verifier that filters proposals by goal membership converts blind search into success and makes learned control unmeasurable; rev4 qualification observed uniform-random proposers reaching the goal more often (93/200) than untrained neural units (72/200) under such a verifier.

**Enforcement tiers (R6).** Each resource limit declares its tier: `enforced` (the runtime interrupts at the limit with no overrun beyond a declared granularity), `bounded` (an external timeout or process limit enforces an upper bound with stated slack), `cooperative` (the computation checks the limit at its own yield points), or `measured` (usage is observed after the fact and judged). Only `enforced` limits support the hard-cap claims of this section. Reports state the tier of every limit, and results from lower tiers are labeled as such.

$$M_{t+1}=\begin{cases}\widehat M_{t+1}&v_t=\mathrm{valid}\\M_t&\text{otherwise}.\end{cases}$$

$$B_{t+1}=B_t-c_t,\qquad J_{t+1}=J_t\oplus(a_t,\Delta_a,V_a,v_t).$$

For iterations without a selected action, use a null action identifier and record the stage outcome; the committed mathematical state is unchanged. Here $c_t$ includes all attempt costs, including $c_a$, generation, verification, publication/invalidation or rollback and cleanup. Debit measured costs exactly once, including attempts that never reach execution. Reserve resources atomically before each stage. At initialization reserve cleanup and terminal capacity; if unavailable, do not start execution and return the minimal failure status through the host. Before generation, bound its resource reservation by unreserved remaining capacity (componentwise for multiple resources). Release unused reservations after each stage; reservations are not expenditures. Never borrow protected cleanup or terminal capacity for generation, scoring, proof search or execution. If insufficient capacity remains for the minimum next stage, terminate. Candidate filtering uses the remaining unreserved capacity after generation/selection charges, and the selected action must pass a final reservation check. Normal bounded generation truncation is not `CAP_EXCEEDED`. Hard caps are enforced by the runtime, not by predicted costs. On cap exhaustion during execution, verification or prepublication preparation, cancel the attempt, discard its overlay, record `CAP_EXCEEDED` as an attempt reason (non-valid verification outcome), and accumulate consumed resources plus cleanup for the single settlement of that stage in Section 14. No immediate second debit is permitted. No partial candidate may commit. Publication must be bounded and atomic; no cancellation may expose a partially published state. If a resource cannot be safely interrupted or bounded, it cannot be used under a claimed hard cap. Unexpected enforcement failure is a fatal integrity failure, not a successful over-budget result.

Before publication, compute the affected dependency closure and prepare updated bindings, certificate revocations and cleared/recomputed flags in the overlay. Revalidate versions and available reserved resources at commit. Publish atomically; on conflict reject and retry only within limits. No candidate generator may observe new bindings with stale summaries.

Certificates bind operation identity/version, preconditions, postconditions, validity domain, error scope, assumptions and dependency versions. Reuse requires applicability checks; invalidated dependencies revoke affected evidence. Over $N$ uses of one certificate, total cost is $C_{proof}+N C_{applicability}+C_{maintenance}$ under constant applicability cost. For variable per-use costs, evaluate the exact measured condition $\sum_{i=1}^N(C_{fresh,i}-C_{applicability,i})>C_{proof}+C_{maintenance}$ (equivalently use the measured per-use averages over the same invocations). Compared with fresh verification costing $C_{fresh}$ per use, reuse pays when $N(C_{fresh}-C_{applicability})>C_{proof}+C_{maintenance}$. If $C_{fresh}\le C_{applicability}$, no $N$ achieves strict break-even under this model. $C_{proof}$ is the measured cost of producing the certificate, including unsuccessful proof search, not an assumed multiple of one fresh verification. Report actual reuse hits divided by verification requests eligible for reuse, and hits divided by all verification requests, by benchmark family; report proof, applicability, maintenance and unknown-proof-search costs separately. No minimum reuse rate is assumed without measured costs. No universal constant-time verification assumption is made.

## 11. Procedure discovery and persistent library

Construct candidate procedures from typed primitive compositions, substitutions, graph rewrites and unresolved procedure placeholders. Evaluate candidates in isolated scopes. A procedure may be used only within its qualified semantic domain.

Separate mathematical qualification $Q_{valid}(p)$ from retention utility $Q_{useful}(p)$. Validity checks type, semantics, effects, scope, error and evidence class. Distinguish formal proof, exhaustive finite verification and scoped statistical qualification. Statistical evidence cannot authorize an unqualified exact fast path.

$$U(p)=\sum_{h=1}^{H}\gamma^h\mathbb E[N_h(p)S_h(p)]-C_{lifecycle}(p).$$

Expected demand $N_h$ and savings $S_h$ are estimates, not guarantees. Lifecycle costs include discovery, proof, storage, selection overhead and maintenance. Initially use conservative measured reuse estimates; learning utility is a separate later research problem. Retain valid useful procedures in the active library; valid novel procedures with unknown demand may enter a bounded probationary tier. Predeclare its entry count, byte budget, retention horizon and exploration allocation. Probationary entries obey the same validity contracts and are scored only within the exploration allocation. At expiry, promote if conservative measured utility is positive, otherwise archive; invalidate immediately when validity is lost. Retire uneconomic entries. Charge probation and indexing costs even when no reuse occurs.

Two episode modes are mandatory:

- **Frozen evaluation:** library snapshot and policy parameters fixed throughout the episode; no promotions, retirements or parameter updates. Runtime applicability masks still exclude invalidated entries without changing snapshot membership. Candidate procedures may be constructed locally but cannot alter the persistent action library.
- **Discovery/adaptation:** qualified library changes may commit at transaction boundaries; parameter updates occur between episodes by default, or at explicitly tested adaptation boundaries. Record old/new snapshot identifiers, policy versions and evidence in $J_t$. No hidden adaptation on held-out evaluation.

Policy training uses a frozen library snapshot per training run by default; utility estimation may update the next snapshot between runs. Joint online learning is a separate experimental condition.

## 12. Resources, progress and termination

Use the cost ledger in Section 10 and the exclusive cost partition in Section 16.4. Use a declared scalarization for optimization and report individual resource metrics separately. Avoid double-counting overlapping wall-clock costs. Hard resource caps are independently enforced; training cost is reported separately and amortized under declared reuse assumptions.

A multistep continuation value avoids rejecting useful setup operations with no immediate task improvement:

$$Q(\mathcal X,a)=\mathbb E[-\lambda c_{step}+V(\mathcal X')],\qquad V^*(\mathcal X)=\max\{V_{stop}(\mathcal X),\max_{a\in\mathcal A_{valid}}Q^*(\mathcal X,a)\}.$$

Here $c_{step}$ includes all incremental continuation costs, not just the transformation kernel. Use bounded estimates rather than assuming exact optimal value is available. Stop value includes task loss and the validity/coverage of the terminal result. Hard constraints cannot be traded for reward: continuation estimates only rank proposals, while runtime guards and independent verification enforce constraints on each trajectory.

| Failure or progress condition | Runtime response |
|---|---|
| Repeated equivalent state without new evidence or progress | Suppress repeated transition; bounded retry |
| Conversion cycle with no net benefit | Require new justification or block cycle |
| Repeated invalid attempt under unchanged dependencies | Mask until relevant state changes |
| Unknown verification | Bounded proof search or alternative; no commitment |
| Error exceeds limit | Reject; refine/recover if feasible |
| Search or allocation cap | Stop branch generation; preserve valid state |
| Goal reached or no beneficial admissible continuation | Return qualified result |
| Budget exhausted or retry limit reached | Return valid partial result or abstain/fail |

**Efficiency ratchet (R7).** Across accepted versions of a procedure, representation or library entry evaluated on the same benchmark family and environment, the measured cost of the latest accepted version becomes the reference for the next. A new version is accepted only if it passes all correctness obligations and its measured cost does not exceed the reference by more than a declared tolerance; tightening happens only on acceptance. The ratchet operates across episodes at adaptation boundaries (Section 11), never inside a frozen evaluation, and environment changes reset it with a recorded reason.

Use a canonical structural fingerprint of relevant bindings/content versions, representation, normalized error certificates, objective-progress bucket, evidence identities, library snapshot and pending obligations. Ignore raw timestamps and attempt counters. Compare fingerprints within a bounded window of the same episode (and policy snapshot); exclude policy parameters from the fingerprint itself; suppress the same action on unchanged relevant inputs after a declared retry count, and detect conversion cycles with no improved certified error, objective progress, evidence or predicted remaining cost. Hash matches are heuristics, not semantic equivalence proofs; confirm structural equality where practical. Allow bounded exploration overrides and report sampled false suppression estimates (unknown when not measurable), cycle frequency and detector cost. Repetition alone is not proof of stagnation. Enforce a predeclared finite hard iteration limit $T_{max}$; increment the iteration counter on every loop entry, including empty generation, failed reservations, rejected attempts and zero-cost modeled operations. Nested loops also require finite caps. Record the counter in $J_t$.

Terminal output is $Y=(y,\sigma,E,V,\rho,reason)$, with status `Exact`, `Bounded`, `Partial`, `Abstained` or `Failed`. Recoverable verification failures are retryable within limits; fatal integrity failures terminate. A partial result must satisfy its declared partial-result contract. Maintain a best-so-far set of immutable, verified output snapshots under a predeclared task ranking and bounded retention budget. At termination, recheck applicability against the final objective and authoritative input versions within reserved terminal capacity. An `unknown` or `invalid` recheck excludes that claim; a weaker partial claim is eligible only with independently valid evidence and a declared partial contract. Ordinary placeholder resolution failure or branch blocking does not invalidate an independently verified snapshot unless its own dependency closure or obligations are affected. Retain unaffected snapshots; exclude affected snapshots unless requalified. Rank eligible claims, not unsupported original claims: the task must predeclare a total ranking over full and partial claim types and their quality, or a deterministic completion of a partial order. Incomparable partial claims use this fixed priority; they do not force abstention. Select the highest-ranked eligible claim and its snapshot, including the last committed state if eligible. Break ties by snapshot ID, then by a stable claim ID if needed. `Exact` requires full objective satisfaction with exact evidence; `Bounded` requires full objective satisfaction under accepted certified error; `Partial` requires a declared partial-result contract; `Abstained` means no eligible result without fatal integrity failure; `Failed` means fatal integrity failure or unrecoverable execution failure with no trustworthy output. For the latter two, $y=\mathrm{None}$. The output fields $(E,V,\rho)$ are the terminal error certificate, evidence and provenance of the selected snapshot, not the last attempted candidate; on abstention/failure they are empty or limited to valid diagnostic evidence. Example partial contract: return a certified lower bound on an event probability from verified disjoint contributions, explicitly leaving the remaining mass unresolved, when the requested full probability cannot be certified. A late rejected attempt does not downgrade an already qualified result. Budget exhaustion, retry exhaustion and no legal action are reason codes, not automatic accuracy downgrades. Fatal integrity failures invalidate affected snapshots; return a result only if independently established unaffected and allowed by the terminal contract. No result is preferable to an unsupported correctness claim.

## 13. Training and adaptation

$$\min_\theta\mathbb E_{g\sim\mathcal T,\tau\sim\pi_\theta(\cdot\mid g)}[L_{task}(\tau)+\lambda C_{total}(\tau)].$$

The expectation includes task and policy stochasticity. Runtime guards enforce hard semantic and budget constraints per trajectory; statistical risk constraints require separate valid qualification, not merely reward penalties. Training may use supervised traces, search distillation, reinforcement learning or differentiable components. No universal differentiability requirement is imposed.

Three timescales: individual transactional steps; within-episode search and allocation; across-episode parameter and library adaptation. Use the snapshot protocol in Section 11 and independent held-out evaluation to prevent leakage. Default training freezes the library per run while allowing training updates to policy parameters between episodes; discovery/adaptation changes library snapshots between runs. Frozen evaluation freezes both parameters and library. Within-episode adaptation is a separately tested condition. Procedure utility estimation and policy learning may be trained separately until their coupling is justified.

## 14. Reference execution loop

```text
initialize state, episode mode, objective, output ranking, T_max
reserve protected cleanup and terminal capacity; iteration = 0
while not terminal and iteration < T_max:
    iteration += 1; record iteration
    reserve bounded generation/selection capacity from unreserved budget
    if reservation unavailable: terminate with budget reason
    generate until k_t or cooperative resource limit, whichever comes first
    if unexpected generation cap violation:
        cancel generation; discard candidates; record CAP_EXCEEDED
        accumulate cleanup costs; settle generation costs once
        release unused reservation; record attempt; bounded retry or stop
        continue only if retry permitted
    filter and score legal candidates within reserved limits
    if unexpected filtering/scoring cap violation:
        cancel selection; discard candidates; record CAP_EXCEEDED
        accumulate cleanup costs; settle generation/selection costs once
        release unused reservation; record attempt; bounded retry or stop
        continue only if retry permitted
    settle generation/selection costs once; release unused reservation
    if no legal candidate: stop or bounded fallback
    select from generated legal candidates; recheck budget and permissions
    reserve execution, verification and publication capacity
    if reservation unavailable: record attempt reason; bounded retry or stop
    open isolated overlay
    execute and verify under enforced caps
    if valid: prepare dependency invalidation and refreshed summaries
    if any execution, verification or prepublication cap exceeded:
        cancel; set outcome non-valid; record CAP_EXCEEDED
    if valid and versions/resources still valid: atomically publish
    else: discard overlay; accumulate cleanup cost for settlement
    settle remaining actual costs once; release unused reservations
    record attempt and snapshot changes; update qualified output snapshots
    evaluate progress, retry limits and termination
select terminal output using Section 12 within protected terminal capacity
settle terminal costs; adapt only at permitted snapshot boundaries
```

## 15. Worked examples

**Exact measure conversion.** For uniform $X$ over integers $0$ through $N-1$, with $N$ divisible by 8, the query $(3X+5)\bmod24=8$ reduces to $X\equiv1\pmod8$. A verified modular representation computes probability $1/8$ without enumerating $N$ states. The policy must observe the modular coefficients, support interval and divisibility facts (or propose a check for them), not receive the reference answer. The derivation is elementary; the research question is whether the system can select or construct it from generic operations. Exact conversion and query-specific reduction must not be confused. In this example the residue modulo 8 happens to suffice, since $3X\bmod24=3(X\bmod8)$ (rev4 stated the opposite; R1). It does not suffice in general: $(5X+5)\bmod24$ requires $X\bmod24$, so a conversion must be checked against the actual query map, not assumed from a convenient modulus. Cost of this conversion, including its independent $O(M)$ verifier, is roughly constant in $N$; it loses to enumeration for small $N$ (Section 8).

**Bounded matrix representation.** For a positive semidefinite matrix $A=U\Lambda U^\top$, retain its top $k$ eigenpairs as $A_k$. In exact arithmetic, $\|A-A_k\|_2=\lambda_{k+1}$ and $\|(A-A_k)x\|_2\le\lambda_{k+1}\|x\|_2$. Numerical implementation requires certified residual/rounding bounds. Dense matrix-vector work scales as $O(n^2)$ versus $O(nk)$ for factored execution. Conversion is worthwhile only when expected downstream savings exceed conversion, proof, selection and recovery costs. This is a proposed benchmark, not a measured speedup.

**End-to-end certified composition.** Let $A$ be symmetric positive definite with certified $\lambda_{min}(A)\ge m>0$. Use $\widehat A=\delta I+U_k\Lambda_kU_k^\top$ to approximate $A=\delta I+U\Lambda U^\top$, with $\delta>0$ and nonnegative eigenvalues of the residual component. The shift is a design choice for certified invertibility, not a universally optimal approximation. Alternatively, a certified lower eigenvalue bound on $\widehat A$ minus $e_A$ supplies a lower bound on the true minimum eigenvalue by Weyl’s inequality, provided it is positive. Certify $\|A-\widehat A\|_2\le e_A$ including numerical errors. Given an approximate solution $\widehat x$, certify $\|b-\widehat A\widehat x\|_2\le r$ including rounding. Then for $x=A^{-1}b$:

$$\|x-\widehat x\|_2\le (r+e_A\|\widehat x\|_2)/m=:e_x.$$

For a decision $c^\top x>t$, certify $|c^\top x-c^\top\widehat x|\le\|c\|_2 e_x$ plus evaluation rounding. The decision is exact if the certified interval lies strictly above $t$ (true) or entirely at or below $t$ (false, including equality); otherwise refine or abstain. Example in exact rational arithmetic: $A=\operatorname{diag}(5,2,1.1)$, $\widehat A=\operatorname{diag}(5,2,1)$, $b=(5,2,1)^\top$, $\widehat x=(1,1,1)^\top$, $m=1$ (a conservative lower bound; the true minimum eigenvalue is $1.1$), $e_A=0.1$, $r=0$. Thus $e_x\le0.1\sqrt3$. For $c=(0,0,1)^\top$ and $t=0.7$, the interval $[1-0.1\sqrt3,1+0.1\sqrt3]$ lies above the threshold. The conversion-to-solve-to-decision chain is certified without claiming the approximate solution is exact. This deliberately benign example has condition number $5/1.1\approx4.55$. For poorly conditioned systems or large perturbations relative to $m$, the bound can become too loose to certify the decision; refine or abstain. The inverse bound is a precondition, not a conclusion of the solve. The rational example is implemented as a test. In randomized qualification (16×16 SPD, rank-4 approximation) the one-shot bound certified essentially nothing once the truncated tail exceeded about 1% of the spectrum, because $e_A\|\widehat x\|$ dominates; refinement (Section 9) with a 10-step cap certified 99–100% of decisions up to tail 0.1–0.2 with zero wrong certified decisions. The shift $\delta$ must keep $\lambda_{min}(\widehat A)-e_A>0$; otherwise the chain abstains before refinement can begin.

## 16. Experimental qualification

### 16.1 Core comparisons

| Configuration | Control | Substrate | Discovery |
|---|---|---|---|
| A | Conventional fixed | Conventional | No |
| B | Adaptive heuristic | Matched operations | No |
| C | Separate learned policies | Common compositional substrate | No |
| D | Shared learned dispatcher | Specialized mechanisms | No |
| E | Shared learned policy | Common compositional substrate | No |
| F | Shared learned policy | Common compositional substrate | Yes |

The primary contrasts are C vs E (joint selection) and D vs E (common compositional semantics against orchestration); E vs F tests cumulative discovery. Match primitive capabilities, training/evaluation budgets, verification guarantees, task coverage and available information. Where substrate differences necessarily change capabilities, report that explicitly and add matched-capability controls. Include strong conventional solvers and oracle choices only as separately labeled reference bounds.

### 16.2 Structured data-flow ablations

Hold mathematical operations and policy capability fixed while comparing unstructured typed storage, fixed descriptors/bit masks, protected overlays, dependency-aware execution, typed placeholders and learned placement. Use both incremental and removal ablations to identify interactions. Compare against competent conventional memory/dataflow implementations, not deliberately inefficient baselines.

### 16.3 Benchmarks and metrics

Benchmark exact modular distributions, sparse linear operators, structured probability models, symbolic recurrences, repeated computation graphs, mixed symbolic-numeric tasks and held-out compositions. Include cases where conversion helps, is neutral or hurts. Test unresolved placeholders, stale handles, invalid permissions, rollback, dependency invalidation, approximation drift and adversarial budget exhaustion.

**Mandatory controls (R9, R8).** Every claim that learned control or development contributes must include, under identical governance, budgets and verifiers: (a) a uniform-random proposer over the same generated candidate sets; (b) the untrained (initial-parameter) policy; (c) the best qualified declared-cost dispatcher. Gains are reported against all three, per benchmark family, with selection overhead included.

Report correctness, coverage/abstention, certified error, wall time, operation counts, peak memory, bytes moved, selection/verification/conversion costs, rollback cost, discovery cost, reuse, training cost and transfer. Use repeated seeds, held-out splits and uncertainty intervals. Compare cost-to-target-accuracy curves at matched coverage and correctness; do not reward cheap abstention.

### 16.4 Operational cost partition and break-even

For each configuration use the same resource units, scalarization and event taxonomy. Partition additive cost into mutually exclusive categories:

| Partition | Charged events |
|---|---|
| Productive | Mathematical kernels and accepted task-directed transformations, including representation conversion, retrieval and recovery that directly produce accepted mathematical objects |
| Overhead | Candidate generation, descriptor encoding, policy inference, orchestration/scheduling in every configuration, speculative or rejected work, verification/proof search, rollback, allocation, routing/data movement, provenance, invalidation, library indexing and maintenance |

Classify mixed events by instrumented exclusive subevents; rejected work is overhead rather than also productive. This convention can make exploratory configurations appear to have higher overhead, but does not double-charge total cost. Report cap-exceeded frequency and consumed kernel cost separately. As a sensitivity analysis, reclassify a predeclared fraction of aborted kernel cost from overhead to productive (never add or subtract total cost), and report both partition terms. Apply the same reclassification rule to both configurations. The total-cost break-even sign is invariant: transferring $x_i$ from overhead to productive cost in configuration $i$ leaves its total unchanged, and shifts both sides of the break-even inequality by $x_D-x_E$. Only attribution changes. Do not credit unverified partial work as a valid output. Use the same classification for D and E. Charge all discovery and training separately in lifecycle comparisons, assigning each event once under the same taxonomy. Storage and peak memory are reported separately or included through a predeclared additive resource-time metric (e.g., byte-seconds with a fixed scalarization weight), not summed as overlapping wall times. Parallel wall time is measured independently; do not apply an additive event-cost identity to overlapping elapsed intervals. Define $C_{total}=C_{productive}+C_{overhead}$ for the declared additive cost. D must use a competent shared dispatcher over matched primitive capabilities, with its orchestration charged as overhead, not an intentionally naive implementation.

Break-even condition:

$$C_{productive}^{D}-C_{productive}^{E}>C_{overhead}^{E}-C_{overhead}^{D}.$$

Measure both sides at matched correctness, coverage and resource limits. Report certificate reuse and unknown-verification rates, bounded proof-search cost, conservative invalidations, candidate-generation and index-update cost versus active library size, cap-exceeded and truncation rates, probationary retention costs, and sampled progress-detector false suppression. Report per-family results and reuse break-even thresholds from measured costs; no universal threshold is assumed. Preregister task distributions, resource caps, primary metrics and success thresholds before qualification. Distinguish discovery of previously unauthored compositions from mathematical novelty; the latter requires independent comparison with existing mathematics.

## 17. Runtime implementation phases (superseded for planning by Section 40)

| Phase | Deliverable | Gate |
|---|---|---|
| 0 | Exact typed substrate, handles, contracts, transactional overlays | Reference agreement and protection tests |
| 1 | Finite measures, exact compact representations, dependency graph, placeholders | Denotation and lifecycle correctness |
| 2 | Bounded descriptor policy and matched controls | Cost-to-accuracy advantage or negative result with measured attribution to named cost channels |
| 3 | Certified approximation and recovery | Valid end-to-end error and decision bounds |
| 4 | Generic procedure construction and reusable certificates | Correct unauthored compositions with net utility |
| 5 | Persistent adaptation and learned placement | Held-out cumulative benefit including overhead |
| 6 | Integrated qualification | Reproducible end-to-end results |

Status after rev4 qualification: Phases 0–1 pass their gates in the reference implementation; Phase 3 passes for the linear-solve chain; Phase 2 has a toy-scale positive-with-attribution result.

Initial implementation should use exact integers/rationals, finite measures, dense/sparse/factored operators, typed expression and procedure graphs, and restricted proof rules. Defer unrestricted theorem proving, arbitrary continuous measures, online library learning and CVaR-constrained training until the earlier gates justify them. Implement a simple correct descriptor layout before optimizing its ABI.

## 18. Core equations and invariants

$$\begin{aligned}
\mathcal X_t&=(M_t,R_t),\\
a_t&\sim\pi_\theta(\cdot\mid\mathcal X_t,\mathcal A_t^{valid}),\\
(\widehat M,\Delta,V)&=\mathcal T_{a_t}(M_t;R_t),\\
M_{t+1}&=\operatorname{Commit}(M_t,\widehat M,\Delta,V),\\
R_{t+1}&=\operatorname{Account}(R_t,\Delta,V),\\
Y&=\operatorname{Terminate}(\mathcal X_T).
\end{aligned}$$

Here $\mathcal A_t^{valid}\subseteq\operatorname{Generate}(\mathcal X_t,k_t)$ is the legal subset after bounded generation and filtering (Section 7). The action equation applies only when this subset is nonempty and selection succeeds; otherwise account for the stage outcome without a mathematical transition.

Non-negotiable invariants: typed semantics are independent of learned preferences; mathematical and search uncertainty remain distinct; protection and verification are runtime enforced; rejected attempts consume resources; approximation is scoped and cumulative; unresolved placeholders cannot masquerade as values; recovery requires evidence; terminal claims match their certificates; step verification is goal-blind; costs carry provenance and claims use measured cost; representation changes require strict certified improvement.

## 19. Open design decisions and limitations

The descriptor widths, instruction encoding, physical storage layout, policy encoder, candidate generator, scheduling strategy, cost scalarization and proof backend are implementation choices, not established optima. The error algebra must be instantiated per supported representation and operation. General equivalence and optimal representation search are not assumed tractable. Library demand forecasting and learned placement remain unqualified. A shared interface alone does not establish a shared constructive substrate or architectural novelty. No novelty claim relative to any specific prior system or even their combination is established without a separate literature and implementation comparison.

Novelty assessment requires a literature comparison and an implementation comparison at matched capability. The contribution claimed here is the specification of a joint architecture and an instrumented program for testing and falsifying its hypotheses, not novelty of any individual mechanism.

This specification consolidates the current design and review amendments. UCA-Core and UCA-Runtime have a reference implementation whose tests pass; that establishes implementability of the contracts, not performance of the architecture.

---

# Part II — UCA-Fabric

## 20. Fabric interface

A fabric is any mechanism that, given runtime-visible observations, returns at most one proposal per unit per step from that unit's generated legal candidate set. The runtime (Part I) owns everything else. A replacement fabric must implement exactly: `observe(unit) → features`, `propagate(states, messages) → states`, `propose(unit, state, candidates) → action | abstain`, and `learn(trajectories) → parameters` at adaptation boundaries. No fabric may read runtime internals beyond Section 22.

## 21. Computational unit

Fabric configurations are versioned. **F0** (rev6) is the GRU activation and mean-message architecture described in this section. **F1** (rev7) is the token encoder of Section 21.1 and the configuration used for every rev7 claim.

$$u_i^t=(h_i^t,\,x_i^t,\,d_i^t,\,q_i^t)$$

| Mechanism | Definition (v0.1) |
|---|---|
| Initialization | Units are created at episode start, one per declared obligation slot (Section 28), with $h=0$. Parameters $\Theta$ are shared by all units; there are no predefined unit classes (no planner, memory or controller units). |
| Observation | A unit sees only: its own observation mask over the task input, its descriptor $d_i$, its binding status $q_i$, and incoming messages. It never sees reference answers, target trajectories or other units' masks directly. |
| Encoding | Typed payloads are encoded by a generic, type-indexed encoder: one-hot operation/source tokens for expression tasks; for numeric payloads, sign and $\log(1+|x|)$ features; unknown types encode as a zero vector with a type tag. Encoders are part of $\Theta$'s fixed interface and are identical for every unit. |
| Activation | $h\in\mathbb R^{H}$, updated once per step: $h_i'=\tanh(W_{upd}[\operatorname{obs}_i;\ \bar m_i;\ 1])$. Activations persist across steps within an episode and reset between episodes. |
| Communication | Message $m_{ij}=$ projection of $h_j$ to the observation width; $\bar m_i$ is the mean over the neural in-neighborhood $N_i$ (Section 23), synchronous (all messages read from step $t$, all updates written at $t+1$). An empty neighborhood yields $\bar m_i=0$. Out-degree is capped (default 2). |
| Proposal | Score each generated candidate with the shared bilinear scorer $s(a)=\phi(a)^\top W_{score}h_i'$; select greedily or by softmax at declared temperature; abstain is always a candidate. |
| Binding | A unit is bound to one obligation slot; it may write only that slot (capability), and reads only through versioned handles. Binding is released when the obligation resolves or the episode ends. |
| Feedback | Commit, reject and block outcomes change the committed state, which changes later observations only through runtime-visible fields ($q_i$, legal candidates). Activations are never rolled back on rejection, and rejection writes nothing else into $h$. |
| Learning | Stages L0–L6 (Section 34). |
| Lifecycle | Units reset each episode in v0.1. Persistence, specialization and retirement belong to UCA-Development and are disabled until Phase 7. |

### 21.1 Fabric configuration F1 (rev7 token encoder)

Each unit holds a set of typed tokens $e_f+e_v$ (field embedding plus value embedding) for the fields its observation mask exposes. Communication appends the neighbour's tokens through a learned map $W_m$. An empty neighbourhood appends nothing. A candidate $a=(o,x_1,\dots,x_k)$ is scored per component: for component $j$ (operation, argument 1…3), a query $q_j+e_{slot}$ attends over the token set, and a head maps the context to scores for that component's values. Then $s(a)=b_{abstain}[a]+\sum_j s_j(a_j)$. Each component's score depends only on attended tokens, which is what lets known parts recombine. Parameters are shared by all units (d = 32, about 4.6k parameters in v0.1).

## 22. Information boundary

Inputs available to a unit, the generator and the fabric's learner at decision time: the task input as declared (including any explicit goal expression that is part of the task), committed bindings and their descriptors, runtime status fields, and messages. Excluded: reference outputs, acceptance results of the current episode, target plans, other episodes' test data, and anything the step verifier computes beyond its valid/invalid/unknown verdict. Learners may use acceptance results of *completed training* episodes (that is how distillation and RL work); they may not use them on held-out evaluation.

## 23. Three graphs

| Graph | Edges | Changed by | Effect of removing an edge |
|---|---|---|---|
| Neural | learned message paths | fabric configuration; adaptive topology only from Phase 6 | changes future proposals only |
| Mathematical | typed data dependencies of committed values | committed transformations | not removable while the dependent value is live |
| Contract | obligations, permissions, evidence | runtime | revokes evidence (Section 10) |

A neural edge never becomes a mathematical dependency, and removing one never invalidates a committed value or certificate. Invalidation follows only mathematical and contract edges.

## 24. Concurrency semantics

Within one fabric step every proposal executes in its own overlay opened against the same committed snapshot. Publication then happens in a deterministic order declared per episode (default: ascending unit id). Each publish revalidates *every* version it read and every version it overwrites (Section 10). A proposal that read a value republished earlier in the same step is stale and is rejected (read–write conflict); two proposals writing the same slot resolve to the first in order (write–write conflict). Rejected proposals are charged. No proposal observes another's uncommitted writes.

## 25. Aggregate resources

Per-unit limits are not sufficient. Every step reserves generation, propagation and proposal capacity for all units from one episode ledger, and parallel units cannot jointly exceed it. If capacity for all proposals is unavailable, proposals are admitted in the deterministic order of Section 24 until the reservation is exhausted; the remainder are recorded as `BUDGET_DEFERRED`, not executed and not charged beyond generation. The ledger invariants of Section 10 hold for the aggregate.

## 26. Determinism and replay

Every source of randomness is a counter-based stream keyed by (episode seed, step, unit id, purpose). Consuming a draw does not depend on whether a proposal later commits, so a rejected proposal does not shift any other unit's stream. Parameter versions and fabric configuration are content-identified and recorded in $J_t$. Given the same seed, parameters, configuration and task input, an episode replays bit-identically in committed state and proposal log. Mathematical correctness (exact, certified) is distinct from numerical reproducibility (bitwise equality of floating-point activations); only the first is a semantic contract, the second is a replay contract that may be relaxed only for declared nondeterministic hardware, with the relaxation recorded.

## 27. Candidate generation

The v0.1 generator is generic and type-directed. It enumerates primitive operations from the active library snapshot and all type-compatible, ready (resolved and readable) argument tuples, plus abstain, filtered by capability, descriptor masks, declared preconditions and remaining budget. It must not use hidden solutions, benchmark-specific trajectories, authored strategies posing as enumeration, or uncharged search.

Generator metrics are reported independently of the fabric:

| Metric | Definition |
|---|---|
| Recall | fraction of tasks where some candidate sequence reaches an accepted terminal state |
| Precision | fraction of candidates that occur in some accepted derivation |
| Branching | mean candidates per unit per step |
| Generation cost | charged units per step |
| Random-selection success | uniform proposer success under goal-blind verification |
| Oracle-selection success | success when choosing the best candidate each step (upper bound) |

High random-selection success means competence sits in generation and governance; fabric gains are reported relative to it.

## 28. Obligations, binding and recruitment

Placeholders (Section 5.4) are computational obligations: what is missing, what must hold of its resolution, and how much may be spent. They carry no notion of drive or motivation. v0.1 rules: (1) each open obligation recruits exactly one unit at episode start; (2) a unit may propose only resolutions of its own obligation; (3) a resolution commits only through the goal-blind verifier and publication; (4) an obligation whose budget is exhausted becomes `FAILED` and blocks dependents (Section 5.4); (5) a unit may re-resolve its obligation while the episode runs, producing a new version and invalidating dependents. Cooperative resolution of one obligation by several units, dynamic recruitment and abandonment policies are Phase 6+ topics.

## 29. Fabric v0.1 configuration

| Parameter | v0.1 | Sweep (later) |
|---|---|---|
| Units | one per obligation (2 in the expression benchmarks) | 8, 16, 32, 64 |
| Activation width $H$ | 64 | 16, 32, 64 |
| Out-degree | 1–2 | 2, 4, 8 |
| Parameter sets | 1 shared | — |
| Structural growth, specialization, placement, online promotion, adaptive topology | disabled | Phases 6–8 |

---

# Part III — UCA-Development

## 30. Procedure formation

A successful verified trajectory yields a candidate procedure only through all of:

1. **Extraction.** Take the committed derivation subgraph of an accepted output.
2. **Generalization.** Replace instance values and input identities by typed parameters; keep operations.
3. **Contract construction.** Parameter and result types, preconditions (domain), postcondition (result equals the composition), and effects (none for pure procedures).
4. **Qualification.** Prove the postcondition over the declared domain by a sound rule; for integer polynomial compositions, exact polynomial identity. Statistical evidence alone cannot qualify an exact procedure.
5. **Economic evaluation.** Measured saving per use versus measured discovery, qualification, indexing and maintenance cost.
6. **Probation.** Bounded tier (declared entry count and horizon); entries are usable and charged.
7. **Promotion or retirement.** Promote when measured utility over the probation window is positive; otherwise archive.

*Memorization versus generalization.* A cached input→output pair is not a procedure. Every procedure is tested on unseen values (and, where applicable, unseen sizes and compositions); a candidate that only reproduces its training instances fails qualification.

## 31. Structural development (deferred until Phase 6)

Operations Allocate, Connect, Disconnect, Specialize, Consolidate, Merge and Retire each follow Candidate → Evaluate → Qualify → Retain/Reject against the incumbent organization at matched task quality and measured lifecycle cost. Growth, sparsity, specialization and connectivity are never rewarded for their own sake. Structural changes take effect only at adaptation boundaries; learned parameters for new structure are initialized from shared parameters; persistent state survives only through versioned snapshots with recorded lineage.

## 32. Interaction with persistent state

A structural or library change creates a new snapshot identifier. Frozen evaluation pins one snapshot. Parameters trained against one snapshot are re-qualified (not assumed valid) against a new one.

## 33. Computational economics

The dispatch order of Section 7 is a core execution principle: qualified cost model first, then default when the saving bound cannot repay selection, then learned selection; when the saving is unknown, use bounded exploration with its cost charged rather than assuming inference pays. Total cost
$C_{total}=C_{neural}+C_{math}+C_{memory}+C_{routing}+C_{search}+C_{verification}+C_{development}$
uses operationally disjoint categories mapped onto Section 16.4's productive/overhead partition.

---

# Part IV — UCA-Lab

## 34. Learning stages

| Stage | Method | Purpose | v0.1 status |
|---|---|---|---|
| L0 | random parameters | untrained baseline | implemented |
| L1 | supervised action selection | basic learnability | implemented (as L2 labels) |
| L2 | search distillation | multistep trajectories | implemented |
| L3 | reinforcement learning with cost | task success and cost | not implemented |
| L4 | distributed credit assignment | coordination | attribution implemented (Section 35) |
| L5 | structural adaptation | organization | deferred |
| L6 | continual learning | cumulative competence | deferred |

## 35. Distributed credit assignment

Counterfactual contribution $D_i=R(A)-R(A_{\setminus i})$, where $A_{\setminus i}$ replaces unit $i$'s proposals by abstention (or by a declared reference policy) with all random streams held fixed (Section 26). It is an attribution measurement first and a training signal only after comparison with shared global reward, local reward, learned value functions and trajectory distillation. No single mechanism is preselected.

## 36. Benchmarks

| Family | Tests | v0.1 |
|---|---|---|
| Arithmetic expression construction | primitive operation selection | yes |
| Distributed compositional expressions | communication necessity | yes |
| Modular transformations | representation selection | yes |
| Sparse/low-rank linear operators, certified decisions | structured computation | yes |
| Repeated computational motifs | consolidation | yes |
| Unseen compositions | generalization | yes |
| Adversarial invalid proposals, budget exhaustion | runtime integrity | yes |
| Symbolic recurrences, dependency resolution at scale, mixed symbolic-numeric, distribution shift | later | no |

*Distributed compositional expressions.* The goal $out=op_2(op_1(in_a,in_b),in_c)$ is split so that no unit observes its own operation: the $t_0$ unit sees $(a,b,op_2)$ and the $out$ unit sees $(c,op_1)$. Each needs the other's information. A central controller receives the union of both observations, so total information and primitive capabilities match.

## 37. Mandatory controls

Uniform random proposer; untrained fabric (L0); fixed heuristic where one exists; qualified cost dispatcher where costs differ; central learned controllers with equal total information: **C1** a central MLP with per-slot heads, **C2** a central relational encoder with the fabric's capacity, and **C3** a central recurrent controller that selects slots sequentially, each tuned on validation exactly as the fabric is (Section 48); a **deterministic routing reference** (declared obligations plus a fixed rule, reported to measure competence supplied by contracts, Section 50); distributed fabric with communication removed (retrained without it); distributed fabric with shuffled messages (messages from a different task at evaluation); oracle selector as an upper reference bound. All configurations share primitive capabilities, generator, verifier, budgets, training data volume and acceptance criteria.

## 38. Metrics

Correctness (exact agreement, invalid-commit rate), coverage (exact/bounded/partial/abstained/failed), efficiency (operations, wall time), neural activity (messages, inference units), search (branching, recall, rejected work), learning (seed variance), generalization (held-out compositions and values), coordination (communication ablation, counterfactual contribution), memory (reuse, retention), verification cost, lifecycle cost, integrity (protection violations, overruns).

## 39. Preregistered acceptance thresholds

### 39.1 Rev6 gates (fixed before rev6 runs; evaluated with k-step success)

| ID | Claim | Threshold | Seeds |
|---|---|---|---|
| P-INT | Runtime integrity | 0 protection violations, 0 budget overruns, 0 wrong certified decisions in all stress runs | all |
| P-GEN | Generator adequacy | recall = 1.0 on the expression families | — |
| P-L3 | Learnability (H1, Phase 3) | trained held-out success ≥ 0.50 and ≥ 10× max(uniform, untrained, 0.01) | 3 of 3 |
| P-COMM | Communication is causally useful (H2, Phase 4) | trained-with-communication exceeds both no-communication and shuffled-message by ≥ 0.30 absolute held-out success | 3 of 3 |
| P-DIST | Distribution vs centralization (H2) | *advantage* requires distributed > central by ≥ 0.05; *non-inferiority* if within 0.05; otherwise *inferior* | 3 of 3 |
| P-PROC | Procedure generalization (H4, Phase 8 precursor) | qualified procedures correct on 100% of 1,000 unseen inputs; memorized caches rejected by qualification | — |
| P-ECON | Library economics (H4) | on a motif-rich stream, library-enabled search reaches ≥ 1.25× success per charged unit vs no library, including discovery and qualification cost | 3 of 3 |
| P-OVH | Overhead gate | gated dispatch has regret ≤ the better of {heuristic, ungated learned} on every task family | 5 of 5 |

A result that misses its threshold is reported as a negative or inconclusive result. Thresholds are not changed after seeing results; any later change requires a new preregistration ID.

### 39.2 Rev7 gates (`experiments/preregistration_rev7.json`, fixed before the sealed run; single-shot metric)

| ID | Claim | Threshold |
|---|---|---|
| P7-L3 | F1 split+comm learns held-out compositions | single-shot ≥ 0.50 and ≥ 10× max(uniform, untrained, 0.01), 3/3 |
| P7-COMM | communication is causally useful | split+comm − max(no-comm retrained, shuffled) ≥ 0.30, 3/3 |
| P7-DIST | distributed vs best of C1, C2 | ≥ +0.05 advantage; within 0.05 non-inferior; else inferior |
| P7-ENC | F1 beats F0 on split+comm | ≥ +0.20, 3/3 |

C3 and the deterministic routing reference were added after this preregistration. They are reported, not gating, and C3 enters the next preregistration.

## 40. Roadmap

| Phase | Deliverable | Gate | Status at rev6 |
|---|---|---|---|
| 0 | Runtime consolidation | Rev5 contracts implemented with regression tests; report discrepancies resolved | evidence exists |
| 1 | Computational primitives | Refinement, generic generator, encoders, procedure library | partial |
| 2 | Minimal fabric | Homogeneous shared-parameter units, fixed topology, safe coupling | safety evidence |
| 3 | Ordinary learnability | P-L3 | see report |
| 4 | Distributed coordination | P-COMM, P-DIST | see report |
| 5 | Joint computation | Cross-family benefit (representation + mathematical families) | unqualified |
| 6 | Adaptive connectivity | Learned topology beats fixed at matched cost | unqualified |
| 7 | Structural development | Allocate/specialize/merge/retire beat incumbent | unqualified |
| 8 | Cumulative competence | P-PROC, P-ECON, then transfer to later learning | precursor only |
| 9 | Integrated qualification | Scaling, transfer, lifecycle economics, reproducibility | unqualified |

## 41. Deferred

BrainOS or any consumer integration; motivation systems; biological realism; consciousness models; large unit populations; custom hardware; optimized binary instruction formats; unrestricted theorem proving; general mathematical equivalence; full online self-modification; general-intelligence claims; architectural novelty claims (these require literature and implementation comparison).

### 41.1 Task-level recurrence (promoted to Section 42 in rev7)

A proposal under review: tasks become typed, versioned objects $\tau=(I,O,C,D,B,P,Q)$ that any authorized component can propose changes to, which adds a task loop $T_{t+1}=\operatorname{Commit}_{\Gamma_T}(T_t,\Delta T_t)$ beside the neural, mathematical and structural loops. It belongs to UCA, not to any consumer: it needs no motivation or drives. Most of it already exists in rev6 in narrower form. Obligations (Section 28) are runtime-created subtasks; refinement requests (Section 9) and placeholder resolution (Section 5.4) are task feedback from the verifier and the substrate.

It is deferred until after Phase 4 for three reasons. First, it adds a new source of hidden competence: a learned task editor can make problems easier. Second, it has no preregistered gate yet. Third, the hypotheses it would test (endogenous decomposition) need a working coordination result first. Its non-negotiable rule is adopted now. **Authority to modify a task is not authority to redefine success.** Internally permitted, within budget: create intermediate objectives, decompose, reprioritize dependents, revise strategy, incorporate new inputs with provenance. Requiring external authorization: relax accuracy or acceptance criteria, change the requested outcome, raise a hard budget. Derived objectives carry their parent task's identity, and terminal acceptance is always evaluated against the original, protected contract.

### 41.2 First breakthrough (defined in advance)

The first real breakthrough is defined in advance: a trained population of homogeneous units, operating through generic primitives and goal-blind verification, learns to coordinate multistep computations on held-out tasks with measurable advantages over matched centralized, heuristic and random controls. Safe computation has reference evidence; learned computation has preliminary evidence; coordinated, self-organizing and cumulative computation are open.


---

# Part V — Rev7 amendments

## 42. State model and UCA-Task (contracts now, implementation after Phase 4)

$\Omega_t=(T_t,H_t,M_t,S_t,R_t)$ (canonical, Section 3): task, neural, mathematical, structural and runtime state. The four adaptive states each have their own transition authority; $R$ changes only through runtime accounting:

$$T'=\operatorname{Commit}_{\Gamma_T}(T,\Delta T),\quad H'=F_\Theta(H,T,M,S),\quad M'=\operatorname{Commit}_{\Gamma_M}(M,\Delta M),\quad S'=\operatorname{Qualify}_{\Gamma_S}(S,\Delta S).$$

This is a conceptual state model. Transitions do not occur simultaneously: within a step, $H$ is computed from a snapshot of $(T,M,S)$; proposals to $M$ and $T$ publish through separate overlays in the Section 24 order, $M$ first; $S$ changes only at adaptation boundaries.

A task object is $\tau=(I,O,C,D,B,P,Q)$: inputs, objectives, constraints, dependencies, budget, priority and status. It is versioned like any block, and invalidation follows its dependency edges.

| Task modification | Authority |
|---|---|
| Create intermediate objectives, decompose, reprioritize dependents, revise strategy | internal, within the task-creation budget |
| Incorporate newly observed inputs | internal, with provenance |
| Relax accuracy or acceptance criteria, change the requested outcome, raise a hard budget | external authorization only |

Rules: (1) authority to modify a task is not authority to redefine success, so terminal acceptance always uses the protected original contract. (2) Derived objectives carry their parent's identity. (3) Task creation draws on a separate, capped task budget, which prevents recursive task explosion. (4) Ablations must separate coordination through neural messages, shared mathematical objects, and shared task state. *Finding that motivates this:* rev7 labels became consistent only once intermediates carried declared obligation contracts (Section 47). Who declares the decomposition is exactly the H5 question.

## 43. Arbitration policies

Reproducibility is separate from priority. Policies: `fixed` (ascending unit id, kept as a control), `rotate` (start position advances each step, the primary policy), `seeded` (a counter-keyed permutation per step), conflict-aware batching and learned arbitration (both later). Every policy is deterministic given its state and seed. Any claimed specialization or hierarchy must survive a change from `fixed` to `rotate`.

## 44. Bounded participation (later configuration)

Participation is a binary matrix $\beta_t\in\{0,1\}^{|U_t|\times|O_t|}$ (unit $i$ participates in obligation $j$ when $\beta_{ij}=1$) with $\sum_i\beta_{ij}\le k_j$. ($\beta$ avoids a clash with the budget $B_t$.) It allows competing proposals, cooperation and independent verification. Participation grants proposal rights, not write authority: every commit still goes through the runtime. Exclusive binding ($k_j=1$) remains the baseline until coordination gates pass.

## 45. Qualification classes

Exact; certified approximation (proven error bound); conditional (valid under verified assumptions); statistical (quantified evidence under stated assumptions); empirical (observed only); unknown. The class propagates with every object and procedure. Reuse never upgrades a class, and an obligation states the minimum class it accepts. A statistical result cannot satisfy an exact obligation.

Composition rule: order the classes exact > certified > conditional > statistical > empirical > unknown. A transformation's output class is the minimum over its inputs' classes and the transformation's own class, with these refinements. Certified error bounds compose by the Section 9 registry (no rule means unknown). Conditional assumptions take the union. Statistical confidences compose by a declared rule (default: union bound on failure probabilities), or the result drops to empirical.

## 46. Attribution levels and cost

A0 global reward; A1 local operation outcomes; A2 dependency-based tracing; A3 sampled counterfactual interventions; A4 learned contribution estimator; A5 exhaustive single-unit removal for small diagnostic cases. Exact single-removal attribution costs $N$ extra evaluations per trajectory; coalition attribution is exponential. Attribution consumes budget and is reported as overhead.

## 47. Training-signal conventions

Search distillation labels must be drawn from accepted derivations whose intermediate bindings satisfy their declared obligation contracts. When several remain, a fixed vocabulary order breaks ties. A purely global tie-break (first accepted derivation over the whole goal) makes an intermediate's label depend on information outside that obligation and destroys compositional generalization (rev7 diagnosis: validation 0.00–0.37 with a global rule, 0.83–1.00 with the contract rule under local information). Enumeration is charged search and here costs about 594 symbolic checks per task, against about 15,000 charged units for uniform-sampling search.

## 48. Evaluation protocol

Three disjoint distributions: training compositions, validation compositions (leave-combinations-out folds inside training), and a sealed test used once per preregistration. All model and hyperparameter selection, for the fabric and for every central baseline, uses validation only. The primary metric is single-shot success: each unit gets one commit opportunity once its inputs are ready. $k$-step success is secondary because the protected terminal check makes it a pass@$k$ measure.

## 49. Composition-depth benchmark (next preregistration)

Unseen operation pairs at the trained depth, then unseen depths (3, 4) with more obligations, then unseen dependency shapes. This requires more than two obligations and is the first scaling step once the Section 39.2 gates are read.

## 50. Competence attribution

Each claim names where its competence comes from. Possible sources: the task specification (the desired computation), obligation contracts (decomposition), the candidate generator (possible solutions), the encoder (representation of relationships), communication (information unavailable locally), the learned policy (selection and coordination), the procedure library (retained knowledge) and the runtime (validity and execution only). The deterministic routing reference measures what contracts plus the generator supply on their own. Learned components are credited only with what they add beyond it.

Capability levels, used for reporting rather than as gates: 0 fixed computation; 1 learned selection; 2 learned coordination over supplied obligations; 3 learned decomposition (the fabric creates its own obligations, H5); 4 learned construction of new procedures; 5 cumulative organization. Rev7 experiments sit at levels 1–2. A claim at level 3 is invalid while obligations are authored.

Obligations as interfaces: $O_i=(X_i,Y_i,P_i,Q_i)$ is satisfied by $f_i$ when $P_i(x)\Rightarrow Q_i(x,f_i(x))$; $O_i$ composes into $O_j$ when $Q_i(x,y)\Rightarrow P_j(y)$ with compatible types, effects and budgets. Making these relations the units' representation (scoring "which relationship satisfies this obligation" rather than "which operation") is a candidate F2 encoder.


---

# Part VI — Rev8: relational computational construction (living)

## 51. Goal-directed obligation construction

Given a target contract $G$ (here an exact polynomial over the inputs) and an outer step $(o,x,\pi)$ meaning $G=o(R,x)$ ($\pi=0$) or $G=o(x,R)$ ($\pi=1$), the runtime computes the residual obligation $R$ exactly:

| Step | Residual $R$ | Defined when |
|---|---|---|
| $G=R+x$ | $G-x$ | always |
| $G=R-x$ | $G+x$ | always |
| $G=x-R$ | $x-G$ | always |
| $G=R\cdot x$ | $G/x$ | $x$ divides $G$ exactly |

$R$ becomes a new obligation with the same exactness class as $G$. Construction recurses until $R$ is an input or a primitive of inputs (hash lookup). A goal equal to an input with no identity operation is built as $(x-x)+x$.

Properties (observed, `uca/backward.py`): correct by construction and re-verified by the terminal contract. Complete on chains, meaning every step has one input operand: 100% at depths 2, 3 and 4 over 2,000 / 500 / 500 random targets. Cost grows about 8× per level (7, 65, 520 residual checks), against more than 500× per level for forward enumeration. **Incomplete on general trees:** 88.6% on balanced depth-2 trees, because $G=A\circ B$ with both $A$ and $B$ composite has no residual defined by inversion alone.

This operation is the architecture's first form of **endogenous obligation construction** (H5): obligations are derived from the goal by exact mathematics, not authored and not guessed. It does not violate Section 42: the protected contract is $G$ itself, and residuals are derived obligations carrying their parent's identity.

## 52. Division of computational labour (extends Section 7 dispatch)

1. **Exact construction first** (Section 51) when every needed step is invertible.
2. **Qualified procedures** (Section 30) as additional outer steps; a procedure with an exact inverse contributes a residual rule.
3. **Learned proposals only for non-invertible choices:** composite splits $G=A\circ B$ (proposing $A$, after which $B$ follows by inversion) and the ranking of outer steps once branching makes exhaustive construction expensive. A learned proposal is always checked exactly. A wrong proposal costs a check and never correctness.
4. **Neural inference must pay for itself** under the Section 7 overhead gate. At depth 2 it does not: inference (~0.6 ms) costs more than all of forward search (~0.3 ms) and about 60× more than backward construction (~0.01 ms).

## 53. Policy placement

Default: one central relational policy (rev7 F1 encoder, used by C2) over a shared token state. Execution, verification and overlays stay parallel where the runtime allows. Centralization applies to decisions, not to the substrate. Distributed decision-making is a configuration retested only under preregistered conditions where it could win: many obligations, observations expensive to centralize, or communication with a cost.

## 54. Construction benchmark ladder

| Stage | Supplied | Learned or constructed | Status |
|---|---|---|---|
| B1 | operations and obligation graph | operation selection | rev7 passed (regression suite) |
| B2 | deeper obligation graph | multistep coordination | pending |
| B3 | partial obligation graph | missing dependency construction | pending |
| B4 | target contract only | decomposition | chains solved by Section 51; learned single-shot failed R8-B4 |
| B5 | several valid solution families | cost-aware construction | pending |
| B6 | previously qualified procedures | reuse and recombination | pending |
| B7 | changing inputs and constraints | dynamic task reconstruction (UCA-Task) | deferred |

## 55. Rev8 gates

Preregistered (`experiments/preregistration_rev8.json`, 01:38 UTC), for the learned single-shot constructor that sees only the target polynomial:

| ID | Threshold | Validation signal | Sealed |
|---|---|---|---|
| R8-B4 | held-out ≥ 0.50 and ≥ 10× uniform, 3/3 | ≈ 0.21 (two folds 0.0) | **fail**: 0.43 / 0.35 / 0.33 (in-distribution 0.55 / 0.47 / 0.30, so underfit rather than a transfer gap) |
| R8-REP | relational − MLP ≥ 0.20, 3/3 | relational ≈ 0.21, MLP ≈ 0.02 | **fail** (2/3): +0.43 / +0.26 / +0.18 |
| R8-ECON | learned + verified fallback faster than enumeration, 3/3 | cannot pass at depth 2 (inference > search) | **fail**: 0.38× / 0.47× / 0.35× (learned is slower) |

**Exploratory, not preregistered (no training, so no leakage):** backward construction (Section 51) on the same sealed tasks reaches 1.00 / 1.00 / 1.00 with 7.6 / 7.4 / 6.4 checks per task, 30–33× faster than enumeration. Learned single-shot construction from the bare target is the wrong tool at this depth; exact construction is the right one.

Planned next preregistration (R8b, written before its runs): composite-split benchmark on balanced trees. Arms: backward construction alone, backward construction plus learned split proposer, and forward search. Gates: coverage reaching 100% with the learned proposer on held-out tree shapes, and fewer checks than forward search at matched coverage.

## 56. Open questions (living)

- Does a learned split proposer generalize across tree shapes, or memorize them as the MLP did?
- Can step ranking cut depth-4 construction (520 checks) without losing completeness?
- How far does exact inversion extend beyond polynomial rings: modular arithmetic (the Section 15 affine example), linear operators via the certified solve chain, and procedures with declared inverses?
- Does the composite-split problem need a factorization primitive in UCA-Core rather than learning?

## 57. Formal foundation (living; adopted 2026-12-09)

Two equations, kept separate: an objective, and a generative rule. An earlier single-objective proposal was reviewed and corrected. Exact inversion is a construction operator, not a closed-form optimum (equivalent derivations of $(a+b)^2$ differ in cost). Error propagation is $E'\preceq\Phi_a(E)+\epsilon_a$, which may amplify, not subadditive. A contraction gives convergence; termination needs a tolerance or a bound. Policy and obligations are coupled, not separable. An objective with no acceptance condition is minimized by doing nothing.

**Principle of least admissible computation** (an objective, not a claimed new law). A trajectory is $\xi=(\Omega_0,a_0,\dots,\Omega_T)$ over the canonical state $\Omega=(T,H,M,S,R)$:
$$\xi^\star_\tau=\arg\min_{\xi\in\mathfrak X_\Gamma(\tau)}\ \sum_{t<T}c(\Omega_t,a_t,\Omega_{t+1}),$$
$$\mathfrak X_\Gamma(\tau)=\{\xi:\ \Omega_0=\mathrm{Init}(\tau),\ \Omega_{t+1}\in\Gamma(\Omega_t,a_t),\ R_t\in\mathcal B_\tau,\ \mathrm{Accept}_\tau(\Omega_T)=1\}.$$
$\xi^\star$ is a reference. UCA approximates it and must not spend more finding it than it saves (Section 7 gate).

**Generative rule: obligation transformation.**
$$G\ \xRightarrow[\Gamma]{a}\ \big(\{G_i\}_{i=1}^{k},\ \psi_a\big),\qquad \Big(\textstyle\bigwedge_i G_i(x_i)\Big)\Rightarrow G\big(\psi_a(x_1,\dots,x_k)\big)$$
under declared domain conditions. Every derived obligation carries its reconstruction $\psi_a$, so subtasks cannot be invented without a proof of how they satisfy the parent. Cost recursion:
$$V(G\mid\Omega)=\min_{a\in\mathcal A_\Gamma(G,\Omega)}\Big[c(a\mid\Omega)+V_{\mathrm{joint}}\big(\{G_i^a\}\mid\Omega_a\big)\Big],$$
with $V_{\mathrm{joint}}\neq\sum_i V(G_i)$ in general, because of shared subresults and contention for resources.

**Instantiation in code (`uca/synth.py`).**
- An inverse step is $G\Rightarrow(\{R\},\ \psi(r)=o(r,x))$.
- A factorization is $G\Rightarrow(\{A,B\},\ \psi(a,b)=a\cdot b)$.
- A forward-table join closes an obligation at zero depth.
- $\mathrm{Accept}$ is exact identity plus an independent numeric check.
- Iterative deepening approximates $\xi^\star$ under a depth proxy for cost, not under true cost.
- The cycle check rejects any $a$ whose residual equals an ancestor goal.

**Learning's role, precisely.** Estimate $\widehat V_\theta(G)\approx V^\star(G)$ or solvability to order candidates. Invoke it only when
$$J_{\text{default}}(\Omega)-J_{\text{guided}}(\Omega)>c_{\text{infer}}(\Omega)$$
at matched correctness and coverage. R8-ECON is this inequality failing at depth 2. R8b measures it on composite splits. The R8b ranker predicts solvability; a learned remaining-cost $\widehat V$ is the next variant.

**Authority, not optimization.** The policy may see the goal; backward construction requires it. The step verifier $V_{\text{step}}(s,a,s')$ stays goal-blind, and terminal acceptance $V_{\text{goal}}$ is separate. Both are enforced by the architecture and cannot be derived from the objective.

**Lifecycle.** $J^\star=\inf_{\pi,\sigma}\mathbb E\big[\sum_n\gamma^n(C_{\text{task},n}+C_{\text{adapt},n}+C_{\text{maint},n})\big]$, with correctness constrained separately. Library savings appear once, inside $C_{\text{task}}$; there is no separate utility term, which would double count. This permits a temporary cost increase to acquire a capability, so the Section 12 ratchet applies to execution configurations, not to adaptation investments.

**Empirical hypotheses (falsifiable, kept separate from the definition).** Each is falsified by its own result:
- obligation construction: derived obligations don't beat strong baselines on total search cost;
- frontier guidance: learned guidance costs more than it saves;
- representation adaptation: representation changes don't improve matched-quality computation;
- cumulative competence: procedures don't reduce lifecycle cost;
- structural adaptation: reorganization doesn't pay after its cost;
- unified construction: integration loses to independently selecting established algorithms.

**Prior art, no novelty claimed.** Dynamic programming, metareasoning, program synthesis, backward chaining, AND-OR search, equality saturation, proof-carrying code, algorithm selection and continual learning. Any contribution would lie in the governed integration, and a literature review comes before any claim.
