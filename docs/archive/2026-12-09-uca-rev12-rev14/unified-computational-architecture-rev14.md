# Unified Computational Architecture, revision 14: geometric phasor fabric

Status: **target architecture, full specification, frozen for Stage 1b implementation.** Date: 2026-12-09. This document stands alone: every component is defined here. It consolidates revisions 12–13.1, the four research passes in `research/` and every preregistered result to date. Results live in two places: the evidence ledger (§2) and the result slots (§28). Revision 11 remains the specification for resource-bounded *synthesis*; the governance rules this fabric uses are restated in §12. Revisions 12, 12.5 and 13 are history. The working theory above all revisions is `emergent-relational-fabric-hypothesis.md`.

**Evidence labels** (attached to every component claim):
- **[LIT]**: established in the cited literature.
- **[OBS]**: observed in our preregistered runs (report named).
- **[DEV]**: seen in development runs only; not evidence.
- **[OPEN]**: untested.

**Spec labels:**
- **[CORE]**: part of the Stage-1 architecture.
- **[STAGED]**: specified, but not enabled until its stage gate passes (§21).
- **[PLACEHOLDER]**: a numeric default that is not tuned; it must be calibrated before it gates anything.

**Reader map.**
- New reader / reviewer: §28 (results to date), then §2, §14, §19, §21.
- Implementer: §3–§8, §12, §15–§16, §22–§23.
- Stage 2+ and theory: §9–§11, §13, §20, §26, plus the theory doc.

**Canonical homes.**

| Topic | Section |
|---|---|
| evidence (E1–E15) | §2 |
| one-step transition | §4.1 |
| stability and neutrality | §4.4 |
| ω-stability design | §4.5 |
| matching rules | §15 |
| statistics rules | §19 |

§27 only summarizes; when it differs from these sections, they win.

**Scope.** Rev14 tests whether the substrate is *capable* of the required computations:
- memory;
- binding;
- transformation;
- composition;
- (Stage 2) useful self-organization of its coupling.

It does **not** test emergence of meaning, self-models or higher-order cognition, which are H8–H10 in the theory doc. No result under rev14 is evidence for them.

---

## 1. Purpose and non-claims

**Purpose.** A trainable recurrent substrate in which computation is the evolution and interaction of many small geometric units. Its organization (which units interact, and how strongly) is itself learned on a slower timescale, under explicit resource constraints.

**Central hypothesis.** Jointly learning geometric dynamics and their organization gives more reusable and adaptable computation than learning parameters inside a fixed architecture. Resource efficiency is a **secondary** claim: H4 reports it and does not gate on it (§14.2). It becomes a gate in Stage 5, where compute matching is the comparison.

**Non-claims.** None of the following is claimed without evidence that meets §19:
- consciousness or emergent intelligence;
- mathematical novelty of any single mechanism;
- superiority over existing architectures.

A stable or beautiful dynamical pattern certifies nothing. Synchrony is not assumed to compute: it can be a consequence of communication (Schneider et al. 2021, *Neuron*) [LIT].

**Summary.** The fabric has $N$ complex (phasor) units whose information lives in *direction*, held by near-neutral memory and integrated with exact rotation. **Bind** writes an input rotated into the frame of a learned context, and **unbind** reads the state rotated back by a query. Coupling between units is gated and budgeted (top-k), and on a slow timescale bounded structural plasticity replaces edges. Rotation is an operator; its value as a *dynamical* feature is still being tested, and oscillation is not a defining property. Current evidence on bind, unbind and transformation is E10 and E14.

## 2. Evidence ledger (canonical)

Research memos: research/01 citation verification; research/02 substrate and baselines; research/03 methods validation; research/04 binding and phase.

**Init caveat:** every [OBS] row from E5 to E10, and E14, was obtained at coupling init 0.5/√N with forward Euler. Under the rev14 primitive (exact rotation, init 0.2/√N) they are **conditional until replicated** in Stage 1b.0 (§21).

| ID | Finding | Label | Source |
|---|---|---|---|
| E1 | Near-unit-modulus recurrent memory solves long delayed recall; gated RNNs at default init struggle at short budgets | [LIT] | Le et al. 2015 (IRNN); Arjovsky et al. 2016 (uRNN); Orvieto et al. 2023 (LRU); Tallec & Ollivier 2018 (chrono init); research/02 |
| E2 | Recurrent capacity must grow with stored pairs, but 4 pairs need < 20 bits. So our binding failure was optimization and the key × value conjunction, not state size | [LIT] | Arora et al. 2023 (Zoology); Schlag et al. 2021; Fu et al. 2023 (H3); research/04 |
| E3 | Binding-by-synchrony is contested in neuroscience. ML synchrony models support phase as a *grouping* code, with limited groups per complex unit | [LIT] | Shadlen & Movshon 1999; Roelfsema 2023; Reichert & Serre 2014; Löwe et al. 2022, 2023; Miyato et al. 2025; research/04 |
| E4 | Phasor (FHRR) binding: elementwise complex multiplication binds, the conjugate unbinds, and superposition holds several pairs with interference | [LIT] | Plate 1995; Kanerva 2009; Frady et al. 2018; Kleyko et al. 2022 |
| E5 | Our complex-state models and the LRU tie at ceiling on recall60/120; the GRU fails at 400 steps | [OBS] | UCA-Rev13-Geometry-Report |
| E6 | Stored information is in direction, not magnitude; unit-modulus states work | [OBS] | Rev13 report T2, T5 |
| E7 | ω = 0 (frozen) trains unstably at delay 120, while learnable ω trains stably. Rev13 R seeds: 1.00 / 0.00 / 0.53. Rev13.1 GX0 seeds: 1.00 / 1.00 / 0.77 / 0.12 / 0.64 | [OBS], **confounded** by Euler growth √(1+ω²Δt²) per substep and by init growth (E13) | Rev13 and Rev13.1 reports; research/02; resolved by §4.5 |
| E8 | A linear readout of additively driven state cannot transform (s + o mod 8); GRU gates, bilinear Q and normalization can | [OBS] | Rev13 report, transform20 |
| E9 | No model (9 architectures) binds on the original task: plateaus equal the key-blind ceiling (exact: 0.5625 / 0.4121) | [OBS] | Rev13 report; research/04 |
| E10 | Bind-write + unbind-readout binds: binding4 0.997 and binding2 1.000 on 5 fresh seeds, vs 0.41 for 9 other models. Removing either operator returns it to the key-blind ceiling. Phase scramble costs 0.45; amplitude scramble costs nothing. Previous-token prior, no matched-prior controls | [OBS] | UCA-Rev13.1-Confirmation-Report (C1, C2, C4) |
| E11 | Rotation helps on frequency-carrying tasks | [OPEN] | research/02 |
| E12 | Adaptive topology, functional organization, higher-order structure | [OPEN] | — |
| E13 | The coupling init used through rev13.1 (0.5/√N) gives an initial one-step Jacobian radius ≈ 1.10 (0.2/√N gives ≈ 1.03), so states grow until saturation bounds them. Memory in those models may be attractor-like | [OBS] (analysis, 20 draws at N = 42 and 64) | §4.2 |
| E14 | In GX, unbind makes transformation **reliable** but not necessary. transform20 seed reliability: 5/5 with unbind, 3/5 without (seeds 1.0 / 0.85 / 0.82 / 0.13 / 1.0) | [OBS] | UCA-Rev13.1-Confirmation-Report (C3 failed) |
| E15 | The rotation laws at readout time are algebraic identities of the architecture, not findings | [LIT] (algebra) | §14.3 |

## 3. State and notation

$$\mathcal F_t=(V,\;G_t,\;z_t,\;\rho_t,\;\Theta_t,\;M_t)$$

| Symbol | Meaning | Shape / type | Stage |
|---|---|---|---|
| $V$ | unit population, fixed size $N$ | index set | CORE |
| $z_t$ | unit states | $\mathbb C^N$ (variant N: $\lvert z_i\rvert=1$) | CORE |
| $\rho_t$ | context register | $\mathbb C^N$ | CORE |
| $G_t=(A,\,g_t)$ | permitted mask $A\in\{0,1\}^{N\times N}$ and active gates $g_t\in[0,1]^{N\times N}$ | | A: STAGED (dense until Stage 2) |
| $\Theta_t$ | learned parameters (§4–§8) | | CORE |
| $M_t$ | registry of consolidated structures $\mathcal C$ (§11) | set | STAGED |
| $x_t$ | input token, vocabulary $\mathcal V$, $t=0..T$ | $\{0..\lvert\mathcal V\rvert-1\}$ | |
| $\odot$, $\bar z$, $\lvert\cdot\rvert$ | elementwise product, conjugate, elementwise modulus | | |

Units have no predetermined semantic role; specialization must be shown by intervention (§18).

**Reset at sequence boundaries.** State persists across input steps within a sequence and is reset between sequences:
- $z_0^-=0$ by default; $z_0^-=\mathbf 1$ for variant N, where 0 is not on the manifold;
- $\rho_0=\mathbf 1$.

The "reset" intervention uses the same per-variant state.

## 4. Primitive dynamics [CORE]

### 4.1 One-step transition (canonical)

For input $x_t$, the transition $(z_{t-1},\rho_{t-1})\mapsto(z_t,\rho_t)$ is computed in this order.

1. **Context and write (§5), once per input step.**
   - For $t\ge1$, update the register: $\rho_t=\mathrm{Step}_\rho(\rho_{t-1},x_{t-1},x_t)$. At $t=0$, $\rho_0=\mathbf 1$.
   - Form the write $w_t=\mathrm{Bind}(x_t,\rho_t)$ (§5.2). Bind has no special case: at $t=0$, $\rho_0=\mathbf 1$, so $f_0=\mathbf 1$ and $w_0=B[x_0]$.
2. **Coupling operator (§6), once per input step.**
   $$\widetilde C_t=\mathrm{Mask}_{\text{top-}k}\big(A\odot g_t(z_{t-1})\odot C\big).$$
   In Stage 1, $A=\mathbf 1$, $g=1$, and no mask is applied.
3. **$K$ substeps of a split integrator**, starting from $z\leftarrow z_{t-1}$. Each substep does:
   1. **Exact rotation:** $z\leftarrow e^{\mathrm i\omega\Delta t}\odot z$. This replaces forward Euler, which grows $\lvert z\rvert$ by $\sqrt{1+\omega^2\Delta t^2}$ per step (research/02; IMEX schemes as in coRNN / LinOSS) [LIT].
   2. **Radial, coupling and drive:** $z\leftarrow z+\Delta t\big[(\mu-\beta\odot\lvert z\rvert^2)\odot z+\widetilde C_t z+w_t\big]$. The radial term is recomputed at every substep.
   3. **Projection (variant N only):** $z\leftarrow z/\max(\lvert z\rvert,\epsilon)$, with $\epsilon=10^{-8}$. A unit whose pre-projection modulus is below $10^{-4}$ keeps its previous angle; the event is counted.

   The result is $z_t$.

After the last input, $K_{\text{think}}$ optional input-free steps run with $w=0$ and $\rho$ held fixed (§16).

**Symmetry.** Steps 3.1–3.3 commute with a global phase $z\mapsto e^{\mathrm i\alpha}z$ when $w_t$ is rotated by the same α. This U(1) equivariance is what makes the readout-time rotation laws algebraic identities (§14.3).

### 4.2 Parameters and initialization

| Parameter | Parameterization | Initialization | Notes |
|---|---|---|---|
| $\mu\in\mathbb R^N$ | free | 0 | neutral growth |
| $\beta\in\mathbb R^N_{>0}$ | softplus(raw) | raw = 0.5413 (β = 1) | saturation; **unchanged** by the E13 init change. Saturation onset shifts and is measured in Stage 1b.0 (state-modulus distribution on blank periods) |
| $\omega\in\mathbb R^N$ | free, or frozen 0 | U(0.5, 3) when learnable | §4.3 |
| $C\in\mathbb C^{N\times N}$ | real and imaginary parts | N(0, (0.2/√N)²) each | Changed from 0.5/√N (E13). With top-k active, each row has $k$ nonzero entries, so the $\sqrt N$ scaling is no longer exact: the §4.4 init test is the ground truth and is rerun whenever $k$ or $N$ changes |
| $B\in\mathbb C^{\lvert\mathcal V\rvert\times N}$ | real and imaginary parts | N(0, 1) | input codes |
| $\phi\in\mathbb R^{\lvert\mathcal V\rvert\times N}$ | angles | U(0, 2π) | binding and unbinding codes |
| $u_a, b_a$ | context gate | $u_a=0$, $b_a=+4$ ($a\approx0.98$, near the previous-token prior) | §5.1 |
| $\Delta t$, $K$ | fixed | 0.1, 2 | declared in every report |

### 4.3 Rotation policy

No default rotation is claimed until H2b is decided.

**Training stability (E7) is a separate question from H2b.** H2b asks whether rotation helps on frequency-carrying tasks (Stage 1c). E7 asks whether learnable ω is needed for stable training; the §4.5 design answers it.

Every Stage-1 comparison runs two arms under exact rotation, **ω learnable** and **ω = 0 frozen**, and each report names its arm.

If H2b fails and §4.5 shows ω is not needed for stability, ω is fixed at 0. Rotation then survives only as the bind/unbind operator.

### 4.4 Stability and neutrality monitoring (canonical)

**Jacobian.** $J\in\mathbb R^{2N\times2N}$ is the full one-input-step Jacobian in **real coordinates** $(\mathrm{Re}\,z,\mathrm{Im}\,z)$, computed by automatic differentiation through all of §4.1 step 3. Real coordinates are required because the dynamics are not holomorphic ($\lvert z\rvert^2$ and the projection depend on $\bar z$), so a complex derivative does not exist. $\varrho(J)$ is its spectral radius. Coupling eigenvalues alone are not sufficient.

**Synchrony.** Let $\mathcal A_t=\{j:\lvert z_{t,j}\rvert>10^{-4}\}$ and $N'=\lvert\mathcal A_t\rvert$. The order parameter is the phase-only Kuramoto quantity $r(t)=\big\lvert\tfrac1{N'}\sum_{j\in\mathcal A_t}e^{\mathrm i\arg z_{t,j}}\big\rvert$, undefined (not logged) when $N'<2$. The amplitude-weighted version $\lvert\sum z_j\rvert/\sum\lvert z_j\rvert$ is reported beside it. The baseline for random phases is $1/\sqrt{N'}$.

| Check | Rule | When | Action |
|---|---|---|---|
| neutral init | $\varrho(J)\in[0.95,1.05]$ at $z=0$ and on 10 short random-input trajectories | before training | fails the run |
| trained memory type | spectrum and fixed points of $J$ on blank-period trajectories; neutral vs attractor [OPEN] | after training | reported |
| divergence | any NaN, or $\max_i\lvert z_i\rvert>10^3$ | every sequence | run counted as failure, rows kept |
| drift | $\varrho(J)$ every 100 training steps | training | logged |
| mask-flip spikes (Stage 2) | $\varrho(J)$ at every input step on which a top-k mask flips, on a 1% sample of evaluation sequences; the 100-step drift cadence would miss these | Stage 2 evaluation | logged; cadence set by the Stage-2 calibration |
| plasticity guard | revert a structural change if $\varrho(J)\notin[0.9,1.1]$ or validation loss worsens > 2% within $S_{\text{rev}}$ | Stage 2 slow steps | revert (§9) |
| synchronization | warning: $r>0.5$ over half a sequence; collapse: $r>0.9$ [PLACEHOLDER] | evaluation | **log only** until a Stage-2 calibration preregisters the thresholds; no guard acts on $r$ before then |

### 4.5 ω-stability design (Stage 1b)

**Design.** Recall120 as a 2 × 2 × 2 factorial:

| Factor | Levels |
|---|---|
| integrator | Euler, exact rotation |
| coupling init | 0.5/√N, 0.2/√N |
| ω | learnable, 0 |

**Metric.** In each (integrator, init) cell, $D_{\text{cell}}$ is the mean paired difference in **per-seed accuracy**, ω learnable minus ω = 0, with the same seed for both arms. It uses a paired-bootstrap CI. Accuracy is computed under the §19 selection rule, the same for both arms. Seed reliability is reported beside it but is not the test statistic. With 10 binary outcomes per arm, a 90% CI on a difference in reliability is about ±0.22 wide, so equivalence on reliability could almost never be shown.

**Margin and seeds.**
- "≈ 0" means TOST equivalence within ±0.10. The observed E7 gaps were 0.29 (rev13.1) and 0.49 (rev13), so the margin is about a third of the smallest observed effect.
- "> 0" means the CI excludes 0.
- Seeds: at least 20 per arm. The final count is set in the 1b preregistration from the per-seed SD measured in 1b.0, for 80% power to show equivalence at ±0.10 when the true difference is 0.

| Exact + 0.2 | Exact + 0.5 | Euler + 0.2 | Conclusion and disposition |
|---|---|---|---|
| ≈ 0 | > 0 | — | E7 was init growth: ω compensated for the 0.5/√N radius. ω is not needed for stability |
| ≈ 0 | ≈ 0 | > 0 | E7 was Euler growth. ω is not needed for stability |
| ≈ 0 | ≈ 0 | ≈ 0 | E7 does not replicate; treat it as seed noise |
| > 0 | any | any | learnable ω aids optimization at a neutral init. This is a training claim, not H2b |
| neither (0 < D, CI includes 0, not equivalent) | any | any | **inconclusive; the most likely outcome.** Keep ω learnable as the training default (the conservative choice), make no mechanism claim, and run H2b independently. Report the cell CIs |

**E7's label after §4.5.** E7 is relabeled only by rows 1–4. If the inconclusive row is the outcome, E7 stays [OBS], confounded. ω learnable is then the training default for conservative reasons, not because the confound was resolved, and no rotation mechanism is claimed before H2b.

Any other pattern is reported as-is, with no causal attribution. The Euler + 0.5 cell reproduces E7 and checks the design.

## 5. Input encoding and the binding operators [CORE]

### 5.1 Context register

$$a_t=\sigma\big(u_a^\top[\,\mathrm{Re}\,B[x_{t-1}],\,\mathrm{Im}\,B[x_{t-1}],\,\mathrm{Re}\,B[x_t],\,\mathrm{Im}\,B[x_t]\,]+b_a\big)\in(0,1),\quad t\ge1$$
$$\rho_t=(1-a_t)\,\rho_{t-1}+a_t\,e^{\mathrm i\phi[x_{t-1}]},\qquad \rho_0=\mathbf 1$$

**Gate.** $a_t$ is a **scalar**: one context per step, matching FHRR's binding of a whole value to a single key. A per-unit gate $a_t\in(0,1)^N$ is a declared variant. $a_t\equiv1$ is the rev13.1 previous-token prior and the default baseline arm.

**Cancellation rule (normative).** The register mixes unit phasors, so per-unit moduli can shrink. For example:
- gate 0.5 at 180° gives $\lvert\rho_i\rvert=0$;
- gate 0.5 at 120° gives modulus 0.5 at 60°.

The **frame** is defined per unit:
$$f_{t,i}=\rho_{t,i}/\lvert\rho_{t,i}\rvert\ \text{ if }\lvert\rho_{t,i}\rvert\ge\rho_{\min},\ \text{otherwise }f_{t,i}=f_{t-1,i},\qquad f_0=\mathbf 1.$$

Because $\lvert\rho_{0,i}\rvert=1$, a previous frame always exists. The switch is not differentiable at $\lvert\rho_{t,i}\rvert=\rho_{\min}$. Gradient flows through whichever branch was taken, and the fallback branch passes no gradient to $\rho_t$. $\rho_{\min}=0.1$ [PLACEHOLDER]; calibration and diagnostics are in §5.6.

The register's limits (it cannot select by content) are in §26.

### 5.2 Bind-write

$$w_t=\mathrm{Bind}(x_t,\rho_t)=B[x_t]\odot f_t$$

Each input is written rotated into the frame of its context (FHRR binding) [LIT; OBS for this substrate, E10]. $w_0=B[x_0]$ follows from $f_0=\mathbf 1$.

### 5.3 Unbind-readout features ("Hk")

$$\hat v_T=z_T\odot e^{-\mathrm i\phi[x_T]}$$

This rotates the final state back by the final input's code, so the query must be the last token (§26).

The unbind code is unit-modulus, so its conjugate and its inverse coincide. Any future unbind by a non-unit code must say which one it uses: $\bar c$ (correlation) or $c^{-1}$ (exact inverse, unstable near 0).

### 5.4 Emergence boundary

**Provided:** the binding and unbinding operations, the geometric representation, recurrence, coupling, plasticity rules.

**Learned:** every code ($B$, $\phi$), the context gate, coupling, routing, readout.

**Must eventually emerge:**
- *what* to bind;
- *when* to retrieve;
- what representations mean;
- higher-order organization.

Supplying the laws of interaction is in scope. Prescribing the organization of intelligence is out of scope: no self-model module, reasoning hierarchy, memory taxonomy or monologue controller.

### 5.5 Re-entrant query [STAGED, Stage 3] [OPEN]

This is the first mechanism in which an internally generated representation drives the next computation. It is needed for two-hop binding (§16).

After the query step $T$, the readout produces a distribution over keys, $p=\mathrm{softmax}(W_k\,\mathrm{features}(z_T))$. The re-entrant unbind code is the **circular mean** of the key codes:
$$u=\sum_k p_k\,e^{\mathrm i\phi[k]},\qquad \hat f=u\big/\sqrt{\lvert u\rvert^2+\epsilon_u^2},\qquad \hat v'=z_{T+1}\odot\overline{\hat f},\qquad \epsilon_u=0.1\ \text{[PLACEHOLDER]}.$$

This is a smooth normalization, chosen over $\max(\lvert u\rvert,\epsilon)$. With $\epsilon=10^{-8}$, an uncertain retrieval (small $\lvert u\rvert$) would get an almost arbitrary direction and a gradient scaled by $1/\lvert u\rvert$. With $\epsilon_u$, $\hat f$ shrinks toward 0 instead, so an uncertain retrieval unbinds weakly rather than wrongly.
Here $z_{T+1}$ is the state after one input-free step.

A convex combination of the *angles* $\sum_kp_k\phi[k]$ is **not** used: it fails at the 0/2π wrap.

**Gradients** flow through the softmax, so the mechanism is fully differentiable. A hard-argmax variant with a straight-through estimator is declared and never mixed within a run. $\lvert u\rvert$ is logged as the retrieval's confidence.

**Control:** the same model given k′ explicitly as a second query token.

### 5.6 Register calibration and diagnostics (Stage 1b development, validation data only)

- **Calibrating $\rho_{\min}$:** sweep {0.01, 0.05, 0.1, 0.2} on validation; choose the smallest value whose binding_graded P = 4 pair-correct is within 0.01 of the best; then freeze.
- **Benign vs pathological cancellation:** log the fraction of steps in fallback per sequence and its correlation with per-sequence error.
  - *benign*: fallback rate does not predict error;
  - *pathological*: the error rate in sequences with fallback exceeds the rate without by a CI-separated margin.

## 6. Coupling, routing and topology

$$\widetilde C_t=\mathrm{Mask}_{\text{top-}k}\big(A\odot g_t\odot C\big)$$

| Mechanism | What changes | Timescale | Stage |
|---|---|---|---|
| parameter learning | strengths $C$ | medium | CORE |
| dynamic routing | active gates $g_t$ | fast | STAGED (2) |
| structural plasticity | permitted mask $A$ | slow | STAGED (2) |

These are kept distinct. Routing is not structural learning; structural learning requires a persistent change to $A$.

**Gate families (Stage 2):**
- static: $g=1$ (the Stage-1 default);
- state-conditioned: $g_{ij}=\sigma(f_\eta(z_i,z_j))$;
- **relational:** $g_{ij}=\sigma(f_\eta(Q_{ij}))$ with $Q_{ij}=z_i\bar z_j$, so relations steer coupling.

The relational and state-conditioned families are compared at matched parameters.

**Top-k budget.** Each row keeps at most $k$ active gates (default 8 [PLACEHOLDER]).
- **Forward:** keep the $k$ largest gate scores per row; ties break by lower column index. Exact float ties are rare, but this is a known positional bias.
- **Backward:** gradient flows through the kept gates' values (masked gradient); dropped entries get zero. A straight-through variant is declared and never mixed within a run.
- **Logging:** the mask is recomputed every input step. Edge turnover and **mask flips between adjacent input steps** are both logged, because threshold crossings can make $\widetilde C_t$ jump and spike $\varrho(J)$.

## 7. Readouts [CORE]

| Readout | Features | Use |
|---|---|---|
| activation | $[\mathrm{Re}\,z_T,\mathrm{Im}\,z_T]$ | baseline |
| unbind (Hk) | $[\mathrm{Re}\,\hat v_T,\mathrm{Im}\,\hat v_T]$ | binding, transformation |
| relational (Hq) | $Q_{ij}$ on the top-k edges, real and imaginary parts | optional and diagnostic. It is invariant to common rotation **by construction**, so never counted as evidence (research/04) |
| **default** | activation ⊕ Hk | Stage 1 |

The output is $y_T=W_o\,\mathrm{features}+b_o$, with complex features entering $W_o$ as stacked real and imaginary parts. Every temporal readout is causal. For sequence outputs the readout runs at every step.

## 8. Learning and timescales

**Objective.** In learnability experiments, $\mathcal L=\mathcal L_{\text{task}}$ (cross-entropy). Later, $\mathcal L+\lambda_c\hat C_{\text{compute}}+\lambda_m\hat C_{\text{memory}}+\lambda_s\hat C_{\text{structure}}$, where each $\hat C$ is a measured quantity or a declared differentiable proxy. Hard limits $C_\bullet\le B_\bullet$ are enforced by the runtime, separately from the penalties.

**Optimizer defaults.** Adam, lr 3·10⁻³ with a per-model LR sweep in gated studies, gradient-norm clip 1.0 (reported for every model), batch 64, no weight decay on $\mu,\beta,\omega,C$.

| Timescale | Update | Schedule |
|---|---|---|
| fast (activity) | §4.1 | every input step |
| medium (parameters) | $\Theta\leftarrow\Theta-\eta\nabla_\Theta\mathcal L$ | every batch |
| slow (structure) | $A\leftarrow\mathcal P(A,\mathcal H)$, §9 | every $S$ training steps, Stage 2+ |

## 9. Structural plasticity [STAGED, Stage 2]

**Trace.** For edges in a candidate pool $\mathcal E_c$ (active edges plus $k$ random inactive candidates per row, resampled every slow step):
$$e_{ij}\leftarrow\mathrm{clip}\big(\rho_e\,e_{ij}+\overline{\mathrm{Re}(z_i\bar z_j)},\,-e_{\max},\,e_{\max}\big),\qquad \rho_e=0.99,\ e_{\max}=10\ \text{[PLACEHOLDER]},$$
where the bar is a batch-and-time average. Correlation is never taken as usefulness on its own.

**Utility.** $U_{ij}$ is the validation-loss increase when the edge is masked. It is estimated by gradient-times-weight, with periodic exact checks on a sample.

**Replacement, per row, at each slow step:**
1. remove up to $r$ (default 1 [PLACEHOLDER]) active edges with the lowest $U_{ij}$, excluding edges still in their grace period;
2. add the same number of inactive candidates with the highest $\lvert e_{ij}\rvert$, keeping the budget fixed (replacement, never growth);
3. initialize each new $C_{ij}=0$, so the change is continuous. A new edge is in the active set and receives gradient $\partial\mathcal L/\partial C_{ij}=\Delta t\sum_t g_{ij}\,\delta_i\,z_j$ (with $\delta$ the adjoint), which is non-zero although $C_{ij}=0$. Its gate starts at 1 under static gating, otherwise at the gate network's output. It is protected from removal for $S_{\text{rev}}$ steps;
4. log every change and keep its reversal for $S_{\text{rev}}$ steps.

**Guard:** §4.4. Every change, including reverted ones, is charged to the ledger (§12).

## 10. Collective modes and diagnostics (analysis, not forward pass)

- **Structural modes:** the Laplacian of $\lvert C\rvert+\lvert C\rvert^\top$ for topology, and the connection Laplacian of the Hermitian part $(C+C^\dagger)/2$ to keep the coupling's phase (Singer & Wu 2012; research/03) [LIT].
- **Dynamical modes:** the local Jacobian, and DMD over trajectories. A global basis may not exist for nonlinear, nonstationary dynamics.
- **Order parameters:** candidate collective variables $q_k(t)=\Phi_k(z_t)$ (mode projections), logged from Stage 2 for the autonomy test (§19).
- **Diagnostics:**
  - participation ratio on phase-aligned trajectories, against an untrained baseline;
  - $r(t)$ as defined in §4.4;
  - pairwise phase-locking values (Lachaux et al. 1999);
  - state energy $\sum\lvert z_i\rvert^2$ (activity, not hardware energy).

"Harmonic" is reserved for demonstrated integer frequency ratios.

## 11. Memory and consolidation [STAGED, Stage 4]

A functional structure is $\mathcal C=(V_c,E_c,\Theta_c,\mathcal I_c)$, where $\mathcal I_c$ is its activation condition. Structures may overlap.

$M_t$ is the registry of structures with their status and history. It is **not** rev11's procedure library $\mathcal L$, which stores symbolic programs; the two stores share no entries.

Status levels:
- **transient:** an active pattern;
- **latent:** reconstructible from connectivity;
- **consolidated:** has dedicated parameters or protected connectivity, recorded in $M_t$.

A structure becomes a consolidation candidate when it meets all of:
- reproducible contribution across seeds;
- causal importance against size- and variance-matched nulls;
- reuse across contexts;
- generalization beyond the contexts where it was found;
- positive value:
$$V(\mathcal C)=\mathbb E\Big[\sum_{h\ge1}\gamma^h\Delta U_h(\mathcal C)\Big]-C_{\text{maint}}(\mathcal C)>0.$$

Consolidation freezes the structure's parameters and protects its edges from replacement. Protection is reversible, and the structure is re-qualified on schedule.

## 12. Governance and integrity

**Resource ledger.** Every run records, per sequence and per training step:
- proxy FLOPs (convention below), with wall time beside them;
- active edges $E$;
- register use;
- peak memory;
- structural changes, including reverted ones.

Rejected or reverted changes are still charged. Budgets are runtime-enforced.

**Proxy-FLOP convention.** One real multiply = 1 FLOP and one real add = 1 FLOP. A complex multiply-accumulate is 8 FLOPs: a complex multiply is 4 multiplies + 2 adds, and accumulation adds 2 more.

Forward cost per input step, for GX at Stage 1:

| Term | FLOPs |
|---|---|
| register + gate | gate dot product over $4N$ reals $8N$; register mix $6N$; frame (modulus, compare, divide) $6N$; total $20N$ |
| write | $6N$ |
| each substep (×$K$) | rotation $6N$ + radial $7N$ + coupling $8E$ + drive sum and Δt step $8N$ |
| readout (query step only) | $2FO$, with $F$ real features ($4N$ for activation ⊕ Hk) and $O$ outputs |

**Stage 1 is dense:** $E=N^2$. At $N=42$, coupling is $8N^2\approx14{,}100$ FLOPs per substep, about 28k per input step, against about 1.1k for the register and write. Coupling is ≈ 95% of GX's forward cost, so proxy-FLOP comparisons across models at Stage 1 are mostly comparisons of recurrent-matrix size.

The per-term counts live in one unit-tested function; this table is its specification. **Training proxy FLOPs** are *estimated* as forward proxy FLOPs × the measured backward/forward wall-time ratio. They are a different quantity from the counted forward proxy FLOPs and are never compared with them or summed with them. FLOPs are never mixed with wall time.

**Admission rule for any new component, variant or structure.** It is admitted only if:
- task coverage does not fall on the preregistered suite;
- it beats the strongest matched alternative on the same substrate by the preregistered margin, judged on paired-bootstrap CIs at ≥ 10 seeds;
- its cost increase is reported in ledger units.

**Non-interference.**
- Evaluation data never trains any model.
- Acceptance and evaluation results are not visible to online learning or structure updates.
- Structure updates use validation data only.

**Sealed-test budget.** Each **gated stage** has one preregistration, covering every hypothesis and design of that stage (Stage 1b: H1, H3, H3e, H7, the §4.5 design). Stage 1b.0 is a **separate preregistration with no sealed test**: it covers replication, calibration and variance estimation, and it can change the architecture (the init revert). The 1b preregistration is therefore written only after 1b.0 concludes, using 1b.0's frozen outcomes. That preregistration gets exactly **one** sealed-test evaluation, on fresh model seeds and a fresh data seed. A change of code after the sealed evaluation requires a new preregistration, new model seeds and a new data seed. Every selection (LR, $\rho_{\min}$, checkpoint) uses validation only.

**Integrity properties (fixed):**
- the semantics of the operators do not depend on learned preferences;
- budgets and protections are enforced by the runtime;
- unstable runs count as failures;
- every reported number traces to a row;
- gates are computed from rows by an analysis function that is unit-tested against fixtures with known outcomes, including one fixture that must fail each gate; the test file's hash is recorded beside the code hash;
- code is hashed into every summary;
- deviations from a preregistration are listed with the data they were tested on;
- **every stage reports its own results, failed gates first, in a §28 slot, with the consequence for each downstream claim.** A failed gate is never omitted, renamed or re-thresholded.

**Protocol.**
- Splits: train, validation (all selection) and sealed test.
- A preregistration contains thresholds, arms, seeds, gate functions by name and a code hash.
- The runner writes one JSON row per (seed, arm, task) and resumes by key.
- Each run declares a memory ceiling.
- Attribution: claims say how much comes from the primitive, the operators, the readout, the prior (bind-write context) and the training budget.

## 13. Application interface: sequence modeling [STAGED, Stage 5]

Forward pointer only. Per token, run §4.1, then $K_n$ input-free steps, and read out $p(x_{n+1}\mid x_{\le n})=\mathrm{softmax}(W_o\,\mathrm{features}(z_n)+b_o)$ at every position. Multimodal input adds code tables $B^{(m)},\phi^{(m)}$. It will be specified in detail when Stage 4 passes.

## 14. Hypotheses

**Thresholds (gated runs, ≥ 10 seeds).** "≥ x" on accuracy means **both**:
- the mean over seeds is ≥ x;
- seed reliability (§17) is at least 0.9 of seeds at x (9/10 at 10 seeds; 18/20 at 20).

A mean cannot pass while hiding a failed seed. Descriptive runs (5 seeds) report the fraction directly (e.g. 4/5) and are never called passes.

### 14.1 Gated hypotheses

| | Test | Gate |
|---|---|---|
| H1 learnability | recall, binding_graded, transform at matched budget | ≥ 0.99 on recall(120) and transform(20), plain variants (no distractors, no extrapolation); binding_graded pair-correct ≥ 0.90 for each P ∈ {1..4}. recall(240), the distractor variant and extrapolation belong to H2a and are not H1 gates |
| H2a geometric memory | vs chrono-GRU, IRNN, ORNN and the LRU block, **beyond plain recall**: delays with distractors, extrapolation to 2× the trained delay, multi-item capacity | CI of the paired difference > 0 |
| H2b rotation | exact-rotation ω-sweep vs ω = 0 on frequency-carrying tasks (Stage 1c) | as H2a |
| H3 relational binding | binding_graded; definitions in §14.3. (a) pair-correct ≥ 0.8 at P = 4; (b) $S^*(P)\le$ the best conventional $S^*(P)$; (c) in-distribution swap; (d) scramble | all four (details below) |
| H3e substrate vs prior | GX vs the **best matched-prior control** (§15) on binding_graded P = 4 pair-correct, same step budget and the same LR grid, each model selecting its own LR (§19). *Best* is the control with the highest **validation** pair-correct, selected before the sealed test; ties go to the fewer parameters. Seeds are set from 1b.0 variance for 80% power at δ | **advantage**: CI lower bound of (GX − control) > 0 **and** the difference ≥ δ = 0.05. **No advantage**: TOST equivalence within ±δ → binding is credited to the prior, not the substrate (§21 fallback). Neither → inconclusive, reported as such |
| H5 structural utility | factorial below; simple effect of adaptivity on the geometric substrate, $J_{G1}-J_{G0}$ | CI excludes 0 and the effect ≥ m₅ |
| H6 joint utility | interaction $\Delta=(J_{G1}-J_{G0})-(J_{C1}-J_{C0})$ | CI of Δ excludes 0 and $\Delta\ge\max(m_6,\ 0.25\cdot\max\lvert\text{main effect}\rvert)$. Gated independently of H5 |
| H7 transformation and composition | transform, transform_perm, single-hop compose; held-out combinations | ≥ 0.95 on held-out compositions |

**H3 details.**
- (a) is an absolute threshold because 0.8 is far above every floor.
- (c) In-distribution swap: insert another value's code into key k's frame mid-sequence. The output changes to the predicted value in ≥ 0.8 of trials, against a control that inserts the same code into an unqueried key's frame.
- (d) Phase scramble: the upper 95% CI bound of pair-correct is ≤ $(1/P)^2$, the uniform-over-shown floor (0.0625 at P = 4). Amplitude scramble: the **upper 95% CI bound of its cost**, meaning the drop in pair-correct from the unscrambled model on the same sequences, is ≤ 0.05.
- (d) is floor-relative because it is a scramble test.

**H5/H6 factorial (Stage 2, ≥ 10 seeds per cell).**

| | fixed (0) | adaptive (1) |
|---|---|---|
| conventional (C) | $J_{C0}$ | $J_{C1}$ |
| geometric (G) | $J_{G0}$ | $J_{G1}$ |

$J$ is held-out accuracy, or proxy FLOPs at equal accuracy. The margins m₅ and m₆ default to +0.05 accuracy or 10% fewer proxy FLOPs [PLACEHOLDER], and are fixed in the Stage-2 preregistration. A failure of H2 does not invalidate H5, and success of H2 does not establish H5.

### 14.2 Reported, not gated

**H4 economy:** the gains hold under the §15 matching rules, per proxy FLOP and per state real. It becomes a gate in Stage 5 (§1).

**Deferred:** H8–H10 (cross-scale integration, recursive representation, functional self-model) are in the theory doc, preregistered only after Stage 3.

### 14.3 Definitions

**Pair-correct.** On a swap-twin pair (identical inputs except that two pairs' values are exchanged), the score is 1 only if both twins are answered correctly. Plain accuracy is reported beside it, against the floor 1/P.

| Floor | Value |
|---|---|
| deterministic key-blind model | 0 |
| uniform guess among shown values | $(1/P)^2$: 0.25, 0.111, 0.0625 at P = 2, 3, 4 |
| uniform guess over all 8 values | 1/64 |

**$S^*(P)$.** The minimum number of state reals at which a model reaches pair-correct ≥ 0.8 at P pairs, interpolated on {16, 32, 64, 128}. Smaller is better. A model that never reaches 0.8 has $S^*=\infty$.

**Overlap.** $\kappa=\langle c(v),\hat v\rangle/(\lVert\hat v\rVert\lVert c(v)\rVert)=a+\mathrm ib$, with $\langle x,y\rangle=\sum_i\bar x_iy_i$ and $s=\mathrm{Re}\,\kappa$. Here $c(v)$ is the mean unbound state over training examples with value $v$. Prototype alignment $\lvert b\rvert/\lvert\kappa\rvert$ is reported.

**Rotation laws (implementation checks, not evidence; E15).** The stored term is $B[v]e^{\mathrm i\phi(k)}$, and unbinding multiplies by $e^{-\mathrm i\phi(q)}$. Applied at readout time:
1. state rotated by θ: $\kappa\to e^{\mathrm i\theta}\kappa$, so $s=a\cos\theta-b\sin\theta$. This is $s_0\cos\theta$ only when $b\approx0$.
2. state and query code rotated together by α: $\hat v$ is unchanged.
3. key and value codes rotated by α before binding, query unrotated: $e^{\mathrm i\alpha}B[v]e^{\mathrm i(\phi(k)+\alpha)}e^{-\mathrm i\phi(k)}=e^{2\mathrm i\alpha}B[v]$, so $\kappa\to e^{2\mathrm i\alpha}\kappa$.

At readout time, laws 1–2 are identities of the readout alone. Law 2: $(e^{\mathrm i\alpha}z_T)\odot e^{-\mathrm i(\phi[x_T]+\alpha)}=z_T\odot e^{-\mathrm i\phi[x_T]}$, whatever the earlier writes were, so no assumption about the dynamics is needed. U(1) equivariance (§4.1) matters only for the mid-sequence versions. Readout-time laws therefore hold for **any** trained parameters, and passing them proves only that the code is correct. They are unit tests, as rev13's T4 should have been.

The **empirical** questions are the mid-sequence versions, where later unrotated writes break the symmetry. Their deviation from the laws is *reported* as a measure of how much later computation depends on absolute phase. It is not gated.

## 15. Baselines, ablations and matching (canonical)

**Conventional baselines:**
- GRU, default and chrono-initialized gate biases;
- IRNN;
- ORNN;
- LRU as a block: complex diagonal recurrence, ring init |λ| ∈ [0.9, 0.999], phase ≤ π/10 (a tuned choice, not a constraint), residual connection and MLP readout;
- optional: expRNN, coRNN, LinOSS.

**Matched-prior controls (for H3e):**
- a GRU fed bigram inputs $(x_{t-1},x_t)$;
- a multiplicatively gated GRU;
- **the same GX with the phasor bind replaced by a learned bilinear write** $w_t=W[x_{t-1}]\odot B[x_t]$ (complex, unconstrained modulus). This isolates *phasor* binding from *any* multiplicative binding on the same substrate.

**Ablations:** no bind ($w_t=B[x_t]$), no unbind, previous-token register ($a\equiv1$), ω = 0, unit modulus (N), frozen coupling, relational-only readout, no projection.

**Analytic reference:** the FHRR capacity curve for $N$ units and $P$ pairs.

**Matching:**
- parameters within 15% of the target (§22);
- state reals reported, plus a state-reals-matched arm;
- the same step budget, LR sweep and clipping for every model.

## 16. Tasks

All generators use 8 symbols, keys at tokens 8–15, BLANK and QUERY, plus operator tokens where needed. Data seeds are separate from model seeds.

| Task | Definition | Floor |
|---|---|---|
| recall(D) | symbol, D blanks, QUERY → symbol; D ∈ {60, 120, 240}. Distractor variant: 25% of blanks replaced by random symbols. Extrapolation: train at D ≤ 120, test at 240 | 1/8 |
| binding_graded(P) | P (key, value) pairs with **distinct** values, QUERY, key → value; P ∈ {1..4}; swap-twin generator | accuracy 1/P; pair-correct per §14.3 |
| transform(D) | s, D blanks, QUERY, operator o ∈ {0..3} → (s + o) mod 8 | 1/8 |
| transform_perm | s, D blanks, QUERY, **two separate operator tokens** o₁, o₂ ∈ {0..3} → $\pi_{o_2}(\pi_{o_1}(s))$. The four fixed permutations of {0..7} are chosen so that $\pi_a\pi_b\ne\pi_b\pi_a$ for every a ≠ b. Hk unbinds by o₂ only | 1/8 |
| compose | pairs, then QUERY, key, operator → (value + o) mod 8 (single hop) | 1/8 |
| two-hop [Stage 3] | k→k′, k′→v, QUERY, k → v. The first unbind is standard Hk by the last token k, giving $\hat k'$; then one input-free step runs; the second unbind uses the re-entrant code $\hat f$ (§5.5). The re-entrant step follows the standard unbind and does not replace it | 1/8 |
| frequency tasks (H2b) | sinusoid frequency discrimination; cue-free interval timing; continuous-signal delay and reconstruction | per task |
| latent rehearsal | any task with $K_{\text{think}}\in\{0,4,16\}$; every baseline gets the same steps | — |

The original `binding` task (values drawn with replacement, key-blind ceiling 0.4121) is retired for gating.

## 17. Evaluation metrics

**Performance:**
- single-attempt accuracy and pair-correct;
- **seed reliability**: the fraction of seeds at or above the task threshold, with a Wilson interval. It is used in the thresholds (§14) and in reliability-type mechanism gates (§19);
- loss;
- time-to-threshold (steps to 90% of final accuracy) and learning-curve AUC;
- held-out lengths and compositions.

**Resources:** parameters, state reals, proxy FLOPs (§12), active edges, wall time, peak memory.

**Dynamics:** §10 diagnostics, the Jacobian spectrum, stability failures, register fallback rate (§5.6).

**Organization (Stage 2+):** each is shown causally (§18):
- edge turnover and mask flips;
- recurrence of structures across contexts;
- selectivity and overlap;
- utility per active resource;
- forgetting;
- consolidation benefit against cost.

## 18. Interventions and ablations

| Intervention | Question | Control |
|---|---|---|
| per-unit random phase | is direction behaviorally relevant? | amplitude scramble ×U[0.5, 1.5] |
| rotation laws, readout-time and mid-sequence | implementation check; phase dependence of later computation (§14.3) | — |
| in-distribution swap | does the model use what it stores? (H3c) | same code into an unqueried key's frame (Zhang & Nanda 2024) |
| state reset mid-sequence | does temporal continuity matter? | — |
| ω = 0 retrained | does rotation contribute dynamically? | exact rotation in both arms |
| freeze routing / freeze plasticity | does reorganization contribute? | matched-parameter static model |
| remove a candidate community | does the structure do something? | size- and variance-matched random sets |
| rewiring nulls ladder: diagonal fixed; within-row permutation; degree-preserving swaps (Maslov & Sneppen 2002); reciprocal pairs kept; readout edges frozen | does learned topology matter? | size-matched non-topological perturbation; acute and retrained versions |
| restore a consolidated structure | can the capability be recovered? | — |

Acute interventions and retrained ablations answer different questions; both are reported.

## 19. Methods and statistics (canonical)

**Seeds and intervals.** ≥ 5 seeds for descriptive results and ≥ 10 for gates. Gates use 95% paired-bootstrap CIs of differences (Agarwal et al. 2021), not thresholds on means alone.

**Selection rule (LR and checkpoint).** Every model, and every arm of a design, runs the same LR grid and selects its own LR by validation; the grid is identical, but the selected LR may differ. The evaluated checkpoint is the one with the best validation accuracy, by the same rule for every arm. Paired comparisons pair by seed, so the initialization and data order match while the selected LR and checkpoint are each arm's own. Holding the LR fixed across arms would be unfair to whichever arm the shared LR suits less, which matters most for ω = 0, whose instability may depend on the LR.

**Mechanism gates.** An ablation gate states its type in advance:
- *necessary*: the ablated model fails on every seed;
- *reliability*: the ablated model's seed reliability falls by a stated amount, judged on the Wilson intervals.

Rev13.1's C3 mixed the two (E14).

**Floor claims.** A CI that contains a floor does **not** show the result is at the floor. "At or below a floor" claims use a one-sided bound: the upper 95% bound ≤ floor + preregistered margin.

**Equivalence and non-inferiority.** Equivalence claims use two one-sided tests (TOST) with the margin stated in advance (H3e, §4.5). Non-inferiority claims state their margin in advance.

**Probing.** Decodability is not use: every representational claim needs an intervention (Belinkov 2022; Hewitt & Liang 2019; Elazar et al. 2021; Geiger et al. 2021).

**Autonomy test for collective variables.** Predict $q_{t+1}$ from $(q_t,u_t)$. Compare against persistence, input-only, random-projection, PCA, DMD and full-state baselines, with the same predictor class for every candidate and held-out skill at several horizons (Barnett & Seth 2023; Rosas et al. 2024).

**Reporting.** Every report declares:
- the integrator;
- the rotation arm;
- the init scale;
- clipping;
- the LR sweep;
- the key-blind or chance floor beside every number.

## 20. Shared space and the research program above Stage 1

Rev14 has three geometric levels:

| Level | What it is | Status |
|---|---|---|
| local | each unit's direction | supported |
| relational | $Q_{ij}$ | supported, but mostly as a *readout* |
| collective dynamical | higher-order organization | the theory's target; untested |

Relational gating (§6) is the step that makes the relational level an active medium. Relations change coupling, which changes future relations: the circular causality of the theory doc.

The register (§5.1) and the re-entrant query (§5.5) are the routes by which the fabric may later bind representations it generated itself. No semantic category (memory, prediction, action) is implemented.

Endogenous cognition (Stage 4+) is specified in the theory doc, with one operational test per capability and baselines given the same input-free steps. Input-free recurrence alone does not demonstrate internal thought: the test is a causal role for internally generated representations.

Within Stages 1–3 there are two endogenous-adjacent pieces:
- the latent-rehearsal *manipulation* (§16), which tests whether extra input-free steps help;
- the re-entrant query (§5.5), which tests whether an internally decoded representation drives the next computation.

## 21. Roadmap (evidence-gated)

| Stage | Content | Gate to proceed |
|---|---|---|
| 0 | rev12 smoke | done |
| 1a | rev13.1 confirmation (C1 perfect ≥ 0.99; C2 beats conventional by ≥ 0.10; C3 ablations cost ≥ 0.30; C4 phase-not-amplitude; `preregistration_geo2.json`) | **done**: C1, C2 and C4 passed; C3 failed; not canonical (§28) |
| 1b.0 | separate preregistration, no sealed test (§12). Replication at the rev14 primitive (exact rotation, init 0.2/√N): recall120, binding4, transform20 at 10 seeds (not a gate: 10 seeds for replication and variance estimation); saturation onset; $\rho_{\min}$ calibration (§5.6); per-seed variance for the 1b seed counts | E5, E8, E10 and E14 replicate within 0.05, or are relabeled conditional on the old init. Either way 1b proceeds, because 1b re-establishes every claim at the new primitive. If binding4 drops > 0.05, revert to init 0.5/√N before 1b and record that the result needs attractor dynamics |
| 1b | H1, H3 (a–d), H3e, H7 at 10 seeds; the §4.5 design; one preregistration, one sealed evaluation | H1, H3, H7 gate the stage. H3e decides whether binding is a substrate or a prior property. §4.5 decides E7 |
| 1c | H2b frequency tasks | reported either way; rotation stays dynamical only if it passes |
| 2 | routing (state-conditioned vs relational), edge replacement, H5/H6 factorial, order-parameter logs, synchrony calibration | H5 and H6, gated separately |
| 3 | functional organization by causal intervention; two-hop with the re-entrant query | causal effect against matched nulls |
| 4 | consolidation; endogenous cognition | §11 and theory-doc criteria |
| 5 | sequence modeling, multimodal integration; H4 gated | matched-compute comparison |
| 6 | emergent-scale program (H8–H10) | theory doc |

**Fallbacks:**
- **H3e no advantage** (equivalence): keep Hk and the phasor code as an efficient implementation of a conventional prior; H3 is answered "no substrate advantage" and the program continues.
- **H3a passes but H3e is inconclusive:** binding works but is not distinguishable from a matched prior. Treat it as H3e equivalence for every downstream claim; no substrate advantage is claimed.
- **binding_graded fails** (H3a): binding is [OPEN] again; test content-addressed and bilinear writes.
- **H2b fails:** apply §4.3.
- **H5 fails:** the fixed geometric architecture is a valid result.
- **Capacity trigger:** if binding_graded P = 4 stays below pair-correct 0.8 at 64 complex units with ≥ 20k steps and an LR sweep, open a rev15 candidate with $\mathbb R^4$ units under SO(4) actions.
- **No advantage anywhere:** if H2a, H3e and H7 all fail against matched controls, the fabric research continues on conventional units.

## 22. Default hyperparameters (Stage 1)

| | Value |
|---|---|
| parameter target | 7,256 = rev12 model C at 48 **complex** units (96 state reals); every model within 15%. GX meets the target at $N$ = 42 complex units because it adds the $B$ and $\phi$ tables |
| units grid for $S^*$ | {8, 16, 32, 64} complex units |
| Δt, K | 0.1, 2 |
| top-k | 8 (Stage 2) [PLACEHOLDER] |
| optimizer | Adam, lr 3·10⁻³ (sweep {1, 3, 10}·10⁻³), clip 1.0, batch 64 |
| steps | 1,000 for Stage 1a and 1b.0; ≥ 20,000 for binding_graded capacity grids |
| eval set | 1,000 sequences, separate data seed |
| $\rho_{\min}$ | 0.1 [PLACEHOLDER], calibrated in 1b.0 |
| $\epsilon_u$ (re-entrant normalization) | 0.1 [PLACEHOLDER], Stage 3 |
| seeds | 10 minimum for gates; ≥ 20 for §4.5; final counts from 1b.0 variance (power 0.8) |
| slow step $S$, replacements $r$, reversal window $S_{\text{rev}}$ | 200, 1, 400 [PLACEHOLDER] |

## 23. Reference implementation map

| Component | File | Build state |
|---|---|---|
| rev13.1 model (bind-write, unbind, Euler, init 0.5/√N) | `osc/osc/geo2.py` | built |
| baselines: GRU, IRNN, ORNN, single-layer LRU, Hq, N, Fz | `osc/osc/controls.py`, `models_full.py` | built |
| tasks: recall, binding, transform | `osc/osc/tasks.py` (frozen), `tasks_geo.py` | built |
| interventions (phase, amplitude, global, reset); diagnostics v1 | `osc/osc/models_full.py` | built; diagnostics superseded by §10 |
| exact-rotation integrator, context register with frame fallback, real-coordinate Jacobian monitor | — | to build (1b.0) |
| binding_graded with swap twins, transform_perm, compose, frequency tasks | — | to build |
| chrono-GRU, bigram GRU, gated GRU, bilinear-write GX, LRU block | — | to build |
| rotation-law unit tests, in-distribution swap, rewiring nulls ladder | — | to build |
| proxy-FLOP counter, seed-reliability and TOST analysis, paired-bootstrap gates | — | to build (extends `experiments/geometry*.py`) |
| routing families, top-k mask, plasticity, ledger | — | to build (Stage 2) |
| re-entrant query | — | to build (Stage 3) |

Key: *1b.0* = replication prerequisite; *to build* without a tag = needed for the Stage 1b gate; *Stage N* = staged. Result status for each built component is in §2 and §28, not here.

## 24. Exclusions (initial implementation)

- no spectral readout by default;
- no symbolic machinery or search inside the fabric;
- no global eigendecomposition in the forward pass;
- no autonomous population growth or heterogeneous unit creation;
- no consolidation before Stage 4.

## 25. Relation to existing architectures

| Family | Shared feature |
|---|---|
| unitary and orthogonal RNNs; LRU / S4 / Mamba | near-neutral memory |
| complex-valued and oscillator RNNs (coRNN, LinOSS, AKOrN) | dynamics |
| vector-symbolic architectures and FHRR | binding |
| fast-weight and linear-attention models | associative recall |
| gated and bilinear (multiplicative) RNNs | multiplicative binding without phasor structure; the bilinear-write GX control (§15) sits here |
| mixture of experts and adaptive graph networks | routing |
| reservoir computing | fixed dynamics with a learned readout |

No individual mechanism is new. The contribution, if any, is whether integrating geometric binding with learned organization helps, measured against these baselines.

## 26. Open risks and known limits

| Risk or limit | Handled in |
|---|---|
| capacity of one complex number per unit | §21 capacity trigger |
| the register is a gated moving average: it can *hold* a key across a gap but cannot *select* among earlier keys by content (its gate sees only $x_{t-1},x_t$). Learned-relevance binding over long or internal context needs a content-addressed gate | [OPEN]; §20 |
| the query must be the last token; a later answer position needs a query-position pointer | [OPEN] |
| non-commuting operations | transform_perm (§16) |
| attractor rather than neutral memory; the E13 init change | §4.4; Stage 1b.0 |
| learnable-ω stability may be an artifact | §4.5 |
| the bind-write prior credited to the substrate | H3e; matched-prior controls (§15) |
| top-k threshold crossings destabilize training | mask-flip logging (§6); §4.4 drift |
| a stage reports only successes | §12 failure-reporting rule |

## 27. Consolidated formulation (summary only; §4.1, §5 and §6 are normative)

$$\rho_t=(1-a_t)\rho_{t-1}+a_te^{\mathrm i\phi[x_{t-1}]}\ (t\ge1),\quad \rho_0=\mathbf 1,\qquad w_t=B[x_t]\odot f_t$$
$$z\leftarrow e^{\mathrm i\omega\Delta t}z,\qquad z\leftarrow z+\Delta t\big[(\mu-\beta\lvert z\rvert^2)z+\widetilde C_tz+w_t\big]\qquad(\times K\text{ per input})$$
$$y_T=W_o\big[\mathrm{Re}\,z_T,\ \mathrm{Im}\,z_T,\ \mathrm{Re}\,\hat v_T,\ \mathrm{Im}\,\hat v_T\big]+b_o,\qquad \hat v_T=z_T\odot e^{-\mathrm i\phi[x_T]}$$
$$\Theta\leftarrow\Theta-\eta\nabla\mathcal L,\qquad A\leftarrow\mathcal P(A,\mathcal H)\ \text{every }S\text{ steps}$$

| Safeguard omitted above | Normative in |
|---|---|
| frame $f_t$ with fallback below $\rho_{\min}$ | §5.1 |
| top-k mask on $\widetilde C_t$ | §4.1 step 2, §6 |
| projection with $\max(\lvert z\rvert,\epsilon)$ (variant N) | §4.1 |
| divergence and Jacobian monitoring | §4.4 |
| per-variant reset state | §3 |

All of this is subject to $C_{\text{compute}}\le B_c$, $C_{\text{memory}}\le B_m$ and $C_{\text{structure}}\le B_s$, enforced by the runtime and charged to the ledger.

Structure shapes activity, activity drives learning, and learning reshapes structure. The fabric supplies the laws of interaction; whether organization worth calling intelligence develops from them is the experimental question.

## 28. Results

### 28.1 Stage 1a: rev13.1 confirmation (2026-12-09)

Report: `docs/current/UCA-Rev13.1-Confirmation-Report.md`. 250 runs on 5 fresh seeds.

**Failed:** C3. Removing unbind cost transform20 only 0.241, against the 0.30 required.

**Passed:**
- C1: GX scored ≥ 0.995 on every task and seed;
- C2: binding4 0.997, against 0.414 for the best conventional model;
- C4: phase scramble costs binding, amplitude scramble does not.

**Verdict:** not canonical.

**Consequences:**
- E10 (binding) is [OBS];
- E14 (unbind makes transformation reliable, not necessary);
- E7 is confounded and is resolved by §4.5;
- C2 is substrate + prior, so H3e is required.

### 28.2 Stage 1b.0 (pending)

### 28.3 Stage 1b (pending)

**Template for every result slot (§12):**
1. **failed** gates first, each with its observed value and threshold;
2. passed gates;
3. verdict;
4. consequences: E-row relabels and the downstream claims they affect;
5. deviations from the preregistration, with the data they were tested on;
6. report path, code hash, test-file hash.

---

## Addendum A — rev14.1 development amendment (2026-12-09, dev seeds 100–102 only; no sealed data touched)

**Change.** Add a *query register* q_t: q_t = (1−c_t) q_{t−1} + c_t e^{iφ[x_t]}, with c_t = σ(u_c·[Re B, Im B of x_t] + b_c), u_c = 0, **b_c = −1** at init. Readout adds Hq-register features z_T ⊙ q̄_T/√(|q_T|²+ε_q²) (ε_q = 0.1) and their unbind by the last token. This closes §26 [OPEN] "the query must be the last token" for the tested orders.

**How it was chosen (all dev, validation-selected):**
| Step | key-then-op compose2 (seeds 100/101/102) |
|---|---|
| rev14 (last-token unbind) | 0.53 / 0.53 / 0.51 |
| + query register, b_c = 4 | 0.75 / 0.63 / 0.60 (3000 steps: 0.79) |
| oracle: gate forced shut on operators | 1.000 / 1.000 (seeds 100, 101): readout is sufficient, the gate is the bottleneck |
| b_c sweep {+2, +1, 0, −1, −2} | 0.81 avg / 0.94 / 0.96 / **1.000 ×3** / 0.998 |

At b_c = 4 the gate is saturated (σ′ ≈ 0.018). A preservation-biased start (b_c = −1) is best.

**Regression check (b_c = −1):** recall120 1.000 ×3; bg4 pair-correct 0.994 / 0.995 / 0.988; transform20 and transform_perm20 1.000 ×3; compose2_opkey 0.998–1.000.

**Matched controls (dev, no LR sweep yet):**
| Control | bg4 pair-correct | compose2 |
|---|---|---|
| GRU | 0.03 | 0.44–0.47 |
| ChronoGRU | 0.03–0.06 | 0.41 |
| BigramGRU | 0.03–0.04 | 0.45 |
| MulGRU | 0.08–0.13 | 0.54–0.72 |
| LRU | 0.04–0.05 | 0.21–0.25 |
| GX14bil | 0.97–0.99 | 0.51–0.53 |

GX14bil matches GX on binding. The binding advantage comes from the multiplicative write into the oscillator state, not from the phasor register specifically, so H3e on bg4 is expected to come out equivalent.

**Known limits (open):**
- The gate input is the current token's embedding only, so c_t is a token classifier by construction. A same-token-different-role test is expected to fail. Next: add the fabric state to the gate input.
- Untested so far: multiple operators, key A → key B → operator, distractors between key and operator, longer-than-trained lengths, and query drift D_query during operators.
- The controls have not had the §19 LR sweep, so no advantage is claimed.

Rev14.1 requires its own Stage 1b.0 preregistration on fresh seeds. These dev numbers are not evidence for any gate.
