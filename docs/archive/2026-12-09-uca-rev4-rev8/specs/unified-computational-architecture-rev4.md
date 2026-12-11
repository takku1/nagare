# Unified Computational Architecture

**Revision:** 4 (build contract).  
**Status:** Proposed architecture; experimental qualification pending.  
**Scope:** Mathematical semantics, execution substrate, structured data flow, learned control, verification, and qualification.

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

$$\mathcal X_t=(M_t,H_t),$$

$$M_t=(r_t,\mathcal L_t,\Gamma_t,E_t,\rho_t,G_t,\mathcal B_t),\qquad H_t=(B_t,\theta_t,J_t).$$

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

$$\mathcal T_a(M_t;H_t)\rightarrow(\widehat M_{t+1},\Delta_a,V_a),\qquad \Delta_a=(c_a,\Phi_a,\epsilon_a,\rho_a).$$

Here $c_a$ is measured transformation-only cost (not the full attempt cost $c_t$ in Section 10), $\Phi_a$ the error propagation rule, $\epsilon_a$ newly introduced error, $\rho_a$ provenance delta, and $V_a$ candidate evidence. Actual accounting is measured independently of policy claims.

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

## 8. Representation optimization and closure

The ideal objective is

$$r^*=\arg\min_{r\in\mathcal R_{adm}(\mu,G,\Gamma,E)}C_{total}(r).$$

Admissibility binds the candidate to the target denotation and declared decision/error scope. This is an optimization objective, not an oracle. The runtime evaluates bounded candidates through the same action space, with explicit representation target $v$ or a bounded policy-selected target. No separate uncharged optimizer exists.

Each operation declares representation closure as `closed`, `not closed`, or `unknown`. Execute directly when closure is established; otherwise convert, verify, approximate within scope, or fall back. Exact conversion preserves denotation. Lossy conversion requires a certificate and records recoverability. Temporary omission, reversible conversion and irreversible deletion are distinct operations.

## 9. Equivalence, error and decision preservation

Exact future-relevant equivalence requires equal observable results under all declared admissible continuations, including relevant effects and termination behavior. General equivalence is undecidable; use sound restricted rules, finite exhaustive checks or proofs. Quotient execution additionally requires compatibility with permitted transitions, including stochastic lumpability where relevant.

Approximate similarity is not an equivalence relation. For cluster anchor $z_C$, certify $\sup_{W\in C}d(W,z_C)\le\epsilon_C$; diameter is at most $2\epsilon_C$. When merging clusters around $z$, a valid new radius is

$$\epsilon_{new}=\max(\epsilon_A+d(z_A,z),\epsilon_B+d(z_B,z)).$$

For a metric, this is a conservative radius bound. Decision preservation requires a separate verified relationship between that metric and decision loss.

Error certificates compose via $E'\preceq\Phi_a(E)+\epsilon_a$ where the error domain supports that expression; otherwise use the operation-specific composition rule. Scalar Lipschitz case: $E'\le L_aE+\epsilon_a$. Numeric, measure, structural and decision errors may require distinct metrics. Valid refinement can decrease error; repeated lossy merges cannot reset it.

For fixed Markov transport, total variation is nonexpansive. For common weights bounded by $0<g_{min}\le g\le g_{max}$, normalized reweighting has a conservative TV Lipschitz bound $2g_{max}/g_{min}$. Adaptive changes to kernels or weights require additional error terms; the common-weight bound does not apply to different adaptive weights without such terms.

| Operation | Input error domain | Output bound / condition |
|---|---|---|
| Exact conversion or rational arithmetic | Exact | Zero, subject to exact execution |
| Fixed Markov transport | TV | Nonexpansive |
| Fixed positive bounded reweighting | TV | Multiply by $2g_{max}/g_{min}$ |
| Matrix-vector product | Operator norm and vector norm | $\|A-\widehat A\|\|x\|+\|\widehat A\|\|x-\widehat x\|$ |
| Linear solve | Operator perturbation and residual | $(r+e_A\|\widehat x\|_2)/m$, with certified $0<m\le\lambda_{min}(A)$; see Section 15 |
| Decision threshold | Scalar interval | For strict greater-than, exact if lower endpoint exceeds threshold or upper endpoint is at most threshold (equality certifies false for strict greater-than) |
| Unsupported composition | Any | Unknown; no approximate commitment |

Maintain a registry of supported error-domain transitions; each benchmark declares required entries before execution. Unknown error-domain properties must remain unknown in the Section 5.2 known-property mask. Exact Phase 0–2 tasks require exact rules; approximate tasks with missing rules are unsupported until qualified.

For a declared loss family $\mathcal D_G$, require a certified upper bound on decision degradation $U^\Delta\le\epsilon_G$. A sufficient example for uniformly Lipschitz loss expectations is $|\mathbb E_\mu\ell-\mathbb E_\nu\ell|\le K W_1(\mu,\nu)$, under appropriate integrability; decision rules and optimization regret require their own scope and derivation. Consequential decisions may additionally require $U^{tail}\le B_{risk}$, using a declared tail metric such as CVaR. Empirical evidence must specify confidence, sampling assumptions and multiplicity/adaptive reuse controls. Evidence classes and their permitted claims are defined in Section 11.

Provenance records source versions, transformations, retained/discarded information, recovery routes and evidence dependencies. Refinement requires retained data, authorized retrieval or recomputation; irreversible loss cannot be recovered by assertion.

## 10. Verification and transactional execution

The independent verifier returns `valid`, `invalid` or `unknown`. It checks semantic contracts, permissions, candidate bindings, cumulative errors, invariants and evidence scope. Unknown does not authorize commitment.

$$M_{t+1}=\begin{cases}\widehat M_{t+1}&v_t=\mathrm{valid}\\M_t&\text{otherwise}.\end{cases}$$

$$B_{t+1}=B_t-c_t,\qquad J_{t+1}=J_t\oplus(a_t,\Delta_a,V_a,v_t).$$

For iterations without a selected action, use a null action identifier and record the stage outcome; the committed mathematical state is unchanged. Here $c_t$ includes all attempt costs, including $c_a$, generation, verification, publication/invalidation or rollback and cleanup. Debit measured costs exactly once, including attempts that never reach execution. Reserve resources atomically before each stage. At initialization reserve cleanup and terminal capacity; if unavailable, do not start execution and return the minimal failure status through the host. Before generation, bound its resource reservation by unreserved remaining capacity (componentwise for multiple resources). Release unused reservations after each stage; reservations are not expenditures. Never borrow protected cleanup or terminal capacity for generation, scoring, proof search or execution. If insufficient capacity remains for the minimum next stage, terminate. Candidate filtering uses the remaining unreserved capacity after generation/selection charges, and the selected action must pass a final reservation check. Normal bounded generation truncation is not `CAP_EXCEEDED`. Hard caps are enforced by the runtime, not by predicted costs. On cap exhaustion during execution, verification or prepublication preparation, cancel the attempt, discard its overlay, record `CAP_EXCEEDED` as an attempt reason (non-valid verification outcome), and accumulate consumed resources plus cleanup for the single settlement of that stage in Section 14. No immediate second debit is permitted. No partial candidate may commit. Publication must be bounded and atomic; no cancellation may expose a partially published state. If a resource cannot be safely interrupted or bounded, it cannot be used under a claimed hard cap. Unexpected enforcement failure is a fatal integrity failure, not a successful over-budget result.

Before publication, compute the affected dependency closure and prepare updated bindings, certificate revocations and cleared/recomputed flags in the overlay. Revalidate versions and available reserved resources at commit. Publish atomically; on conflict reject and retry only within limits. No candidate generator may observe new bindings with stale summaries.

Certificates bind operation identity/version, preconditions, postconditions, validity domain, error scope, assumptions and dependency versions. Reuse requires applicability checks; invalidated dependencies revoke affected evidence. Over $N$ uses of one certificate, total cost is $C_{proof}+N C_{applicability}+C_{maintenance}$ under constant applicability cost. For variable per-use costs, evaluate the exact measured condition $\sum_{i=1}^N(C_{fresh,i}-C_{applicability,i})>C_{proof}+C_{maintenance}$ (equivalently use the measured per-use averages over the same invocations). Compared with fresh verification costing $C_{fresh}$ per use, reuse pays when $N(C_{fresh}-C_{applicability})>C_{proof}+C_{maintenance}$. If $C_{fresh}\le C_{applicability}$, no $N$ achieves strict break-even under this model. Report actual reuse hits divided by verification requests eligible for reuse, and hits divided by all verification requests, by benchmark family; report proof, applicability, maintenance and unknown-proof-search costs separately. No minimum reuse rate is assumed without measured costs. No universal constant-time verification assumption is made.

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

**Exact measure conversion.** For uniform $X$ over integers $0$ through $N-1$, with $N$ divisible by 8, the query $(3X+5)\bmod24=8$ reduces to $X\equiv1\pmod8$. A verified modular representation computes probability $1/8$ without enumerating $N$ states. The policy must observe the modular coefficients, support interval and divisibility facts (or propose a check for them), not receive the reference answer. The derivation is elementary; the research question is whether the system can select or construct it from generic operations. Exact conversion and query-specific reduction must not be confused: a residue modulo 8 alone does not preserve the full distribution of $(3X+5)\bmod24$.

**Bounded matrix representation.** For a positive semidefinite matrix $A=U\Lambda U^\top$, retain its top $k$ eigenpairs as $A_k$. In exact arithmetic, $\|A-A_k\|_2=\lambda_{k+1}$ and $\|(A-A_k)x\|_2\le\lambda_{k+1}\|x\|_2$. Numerical implementation requires certified residual/rounding bounds. Dense matrix-vector work scales as $O(n^2)$ versus $O(nk)$ for factored execution. Conversion is worthwhile only when expected downstream savings exceed conversion, proof, selection and recovery costs. This is a proposed benchmark, not a measured speedup.

**End-to-end certified composition.** Let $A$ be symmetric positive definite with certified $\lambda_{min}(A)\ge m>0$. Use $\widehat A=\delta I+U_k\Lambda_kU_k^\top$ to approximate $A=\delta I+U\Lambda U^\top$, with $\delta>0$ and nonnegative eigenvalues of the residual component. The shift is a design choice for certified invertibility, not a universally optimal approximation. Alternatively, a certified lower eigenvalue bound on $\widehat A$ minus $e_A$ supplies a lower bound on the true minimum eigenvalue by Weyl’s inequality, provided it is positive. Certify $\|A-\widehat A\|_2\le e_A$ including numerical errors. Given an approximate solution $\widehat x$, certify $\|b-\widehat A\widehat x\|_2\le r$ including rounding. Then for $x=A^{-1}b$:

$$\|x-\widehat x\|_2\le (r+e_A\|\widehat x\|_2)/m=:e_x.$$

For a decision $c^\top x>t$, certify $|c^\top x-c^\top\widehat x|\le\|c\|_2 e_x$ plus evaluation rounding. The decision is exact if the certified interval lies strictly above $t$ (true) or entirely at or below $t$ (false, including equality); otherwise refine or abstain. Example in exact rational arithmetic: $A=\operatorname{diag}(5,2,1.1)$, $\widehat A=\operatorname{diag}(5,2,1)$, $b=(5,2,1)^\top$, $\widehat x=(1,1,1)^\top$, $m=1$ (a conservative lower bound; the true minimum eigenvalue is $1.1$), $e_A=0.1$, $r=0$. Thus $e_x\le0.1\sqrt3$. For $c=(0,0,1)^\top$ and $t=0.7$, the interval $[1-0.1\sqrt3,1+0.1\sqrt3]$ lies above the threshold. The conversion-to-solve-to-decision chain is certified without claiming the approximate solution is exact. This deliberately benign example has condition number $5/1.1\approx4.55$. For poorly conditioned systems or large perturbations relative to $m$, the bound can become too loose to certify the decision; refine or abstain. The inverse bound is a precondition, not a conclusion of the solve. This is an analytic example, not an implemented test.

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

## 17. Implementation roadmap

| Phase | Deliverable | Gate |
|---|---|---|
| 0 | Exact typed substrate, handles, contracts, transactional overlays | Reference agreement and protection tests |
| 1 | Finite measures, exact compact representations, dependency graph, placeholders | Denotation and lifecycle correctness |
| 2 | Bounded descriptor policy and matched controls | Cost-to-accuracy advantage or negative result with measured attribution to named cost channels |
| 3 | Certified approximation and recovery | Valid end-to-end error and decision bounds |
| 4 | Generic procedure construction and reusable certificates | Correct unauthored compositions with net utility |
| 5 | Persistent adaptation and learned placement | Held-out cumulative benefit including overhead |
| 6 | Integrated qualification | Reproducible end-to-end results |

Initial implementation should use exact integers/rationals, finite measures, dense/sparse/factored operators, typed expression and procedure graphs, and restricted proof rules. Defer unrestricted theorem proving, arbitrary continuous measures, online library learning and CVaR-constrained training until the earlier gates justify them. Implement a simple correct descriptor layout before optimizing its ABI.

## 18. Core equations and invariants

$$\begin{aligned}
\mathcal X_t&=(M_t,H_t),\\
a_t&\sim\pi_\theta(\cdot\mid\mathcal X_t,\mathcal A_t^{valid}),\\
(\widehat M,\Delta,V)&=\mathcal T_{a_t}(M_t;H_t),\\
M_{t+1}&=\operatorname{Commit}(M_t,\widehat M,\Delta,V),\\
H_{t+1}&=\operatorname{Account}(H_t,\Delta,V),\\
Y&=\operatorname{Terminate}(\mathcal X_T).
\end{aligned}$$

Here $\mathcal A_t^{valid}\subseteq\operatorname{Generate}(\mathcal X_t,k_t)$ is the legal subset after bounded generation and filtering (Section 7). The action equation applies only when this subset is nonempty and selection succeeds; otherwise account for the stage outcome without a mathematical transition.

Non-negotiable invariants: typed semantics are independent of learned preferences; mathematical and search uncertainty remain distinct; protection and verification are runtime enforced; rejected attempts consume resources; approximation is scoped and cumulative; unresolved placeholders cannot masquerade as values; recovery requires evidence; terminal claims match their certificates.

## 19. Open design decisions and limitations

The descriptor widths, instruction encoding, physical storage layout, policy encoder, candidate generator, scheduling strategy, cost scalarization and proof backend are implementation choices, not established optima. The error algebra must be instantiated per supported representation and operation. General equivalence and optimal representation search are not assumed tractable. Library demand forecasting and learned placement remain unqualified. A shared interface alone does not establish a shared constructive substrate or architectural novelty. No novelty claim relative to any specific prior system or even their combination is established without a separate literature and implementation comparison.

Novelty assessment requires a literature comparison and an implementation comparison at matched capability. The contribution claimed here is the specification of a joint architecture and an instrumented program for testing and falsifying its hypotheses, not novelty of any individual mechanism.

This specification consolidates the current design and review amendments. It defines a candidate architecture and a staged experimental program, not an implemented or validated system.
