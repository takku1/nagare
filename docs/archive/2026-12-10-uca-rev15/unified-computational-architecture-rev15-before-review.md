# Unified Computational Architecture, revision 15: geometric phasor fabric testbed

Status: **current specification. Complete and standalone.** Date: 2026-12-09.

Every definition, rule, hypothesis, control and result needed to build, run and judge the fabric is in this document. Earlier revisions (12–14), their addenda, the benchmark draft and the theory note are history, archived in `docs/archive/2026-12-09-uca-rev12-rev14/`. Nothing here depends on them. Where this document cites a report, the finding itself is restated in the evidence ledger (§3).

**This is a testbed, not a product component.** It asks whether a geometric recurrent substrate gives computation that is better, cheaper or more reusable than matched alternatives. It is deliberately not tailored to any consumer. A downstream system uses it only through the interface contract in §17, and no design choice here may be justified by one consumer's needs.

**Evidence labels:**
- **[LIT]** established in the cited literature;
- **[OBS]** observed in our preregistered runs (report named);
- **[DEV]** seen in development runs only (dev seeds 100–102); never evidence for a gate;
- **[OPEN]** untested.

**Spec labels:**
- **[CORE]** part of the Stage-1 architecture;
- **[STAGED]** specified, but enabled only when its stage gate passes (§16);
- **[PLACEHOLDER]** an untuned numeric default; it must be calibrated before it gates anything.

**Reader map.**
- Reviewer: §21 (results and development record), then §3, §10, §12, §16.
- Implementer: §4–§9, §13, §15, §17–§19.
- Theory and later stages: §2, §6–§7, §16, §20.
- What failed and why: §3 (E22–E26 reading), §21.3.

**Canonical homes.** When a summary disagrees with one of these sections, the section wins.

| Topic | Section |
|---|---|
| evidence (E1–E26) | §3 |
| one-step transition | §5.1 |
| query register and gate modes | §5.4 |
| stability monitoring | §5.6 |
| tasks | §8 |
| controls and matching | §9 |
| hypotheses and gates | §10 |
| statistics and selection | §12 |
| interface contract | §17 |

---

## 1. Purpose, hypothesis and non-claims

**Purpose.** A trainable recurrent substrate in which computation is the evolution and interaction of many small geometric units, whose organization (which units interact, and how strongly) is itself learned on a slower timescale under explicit resource limits.

**Central hypothesis.** Jointly learning geometric dynamics and their organization gives more reusable and adaptable computation than learning parameters inside a fixed architecture.

**Secondary claim.** Resource efficiency. It is reported from Stage 1 (H4) and gated only at Stage 5, where compute matching is the comparison.

**What rev15 tests (Stages 1–3):**
1. **capability**: memory, binding, transformation, composition and context control;
2. **attribution**: which ingredient produces each capability (the multiplicative operator, the phasor code, recurrent dynamics, coupling, oscillation);
3. **coexistence**: whether one trained fabric holds all capabilities and combines them in one sequence;
4. **limits**: where it breaks, as capacity and length curves;
5. **organization** (Stage 2+): whether learning the coupling structure helps.

**Non-claims.** None of the following is claimed without evidence that meets §12:
- consciousness, understanding or emergent intelligence;
- novelty of any single mechanism (none is new; §20);
- superiority over existing architectures.

A stable or beautiful dynamical pattern certifies nothing. Synchrony is not assumed to compute; it can be a consequence of communication (Schneider et al. 2021) [LIT].

**What changed from rev14, in one paragraph.**
- A **query register** with a learned, preservation-biased gate removes the rule "the query must be the last token" (E16–E18).
- Gate modes G0/G1/G2 test token-, state- and relation-conditioned control (§5.4). The state gate G1 is the default: the token gate fails role-conflict (E22).
- The control set becomes a **mechanism-isolation ladder** (§9): bilinear write on the same fabric, real-valued bilinear recurrence, a GRU given the same operators, a dynamics-free FHRR memory, a coupling-free fabric, a frozen fabric and a small transformer. Development data show the multiplicative operator, not the phasor code, carries binding (E19–E21).
- **Joint training, interleaved tasks, held-out generalization and capacity curves** become explicit tracks (§8, §10.3). Development shows where the architecture breaks: iterated operators, distractors, held-out combinations and length (E24).
- A consumer-agnostic **interface contract** (§17).

## 2. Research program (self-contained)

The program asks whether intelligence-relevant organization can develop in a substrate that supplies only laws of interaction. It runs on three geometric levels:

| Level | What it is | Status |
|---|---|---|
| local | each unit's direction (phase) and modulus | supported for memory and binding (E5, E6, E10) |
| relational | pairwise relations $Q_{ij}=z_i\bar z_j$ and relations between inputs and held context | used in readouts and the G2 gate; causal role [OPEN] |
| collective | higher-order organization of many units (modes, communities, routing patterns) | the program's target; untested |

**Circular causality (the core idea).** Relations change coupling (routing, §6), coupling shapes future activity, and activity drives learning of relations and structure (plasticity, §7.2). Whether this loop produces organization worth calling computation is the experimental question.

**Emergence boundary.**
- **Provided:** the binding and unbinding operations, the geometric representation, recurrence, coupling, the register mechanisms, plasticity rules.
- **Learned:** every code ($B$, $\phi$, $W$), every gate, coupling, routing and readout.
- **Must eventually emerge:** what to bind, when to retrieve, what representations mean, higher-order organization.
- **Out of scope:** prescribing the organization of intelligence. No self-model module, reasoning hierarchy, memory taxonomy or monologue controller.

**Later hypotheses (stated now, preregistered only after Stage 3):**
- **H8 cross-scale integration:** collective variables predict and causally constrain unit activity better than unit-level descriptions (autonomy test, §12).
- **H9 recursive representation:** internally generated representations re-enter the fabric and drive subsequent computation, beyond the re-entrant query (§5.8).
- **H10 functional self-model:** the fabric represents its own state in a way that is causally used to control computation.

No rev15 result is evidence for H8–H10.

## 3. Evidence ledger (canonical)

**Init caveat.** E5–E10 and E14 were obtained at coupling init 0.5/√N with forward Euler. Under the rev15 primitive (exact rotation, init 0.2/√N) they are conditional until Stage 1b.0 replicates them (§16).

| ID | Finding | Label | Source |
|---|---|---|---|
| E1 | Near-unit-modulus recurrent memory solves long delayed recall; gated RNNs at default init struggle at short budgets | [LIT] | Le et al. 2015; Arjovsky et al. 2016; Orvieto et al. 2023; Tallec & Ollivier 2018 |
| E2 | Recurrent associative capacity must grow with the number of stored pairs; small pair counts need few bits | [LIT] | Arora et al. 2023 (Zoology / MQAR); Schlag et al. 2021 |
| E3 | Binding-by-synchrony is contested in neuroscience. ML synchrony models support phase as a grouping code | [LIT] | Shadlen & Movshon 1999; Reichert & Serre 2014; Löwe et al. 2022; Miyato et al. 2025 |
| E4 | Phasor (FHRR) binding: elementwise complex multiplication binds, the conjugate unbinds, and superposition holds several pairs with interference | [LIT] | Plate 1995; Kanerva 2009; Frady et al. 2018; Kleyko et al. 2022 |
| E5 | Complex-state models and the LRU tie at ceiling on recall at delays 60 and 120; the GRU fails at 400 steps | [OBS] | Rev13 geometry report |
| E6 | Stored information is in direction, not magnitude; unit-modulus states work | [OBS] | Rev13 report |
| E7 | ω = 0 trained unstably at delay 120 while learnable ω was stable (seeds 1.00/0.00/0.53 and 1.00/1.00/0.77/0.12/0.64). **Confounded** by Euler growth and init growth (E13) | [OBS], confounded | Rev13, Rev13.1 reports; resolved by §5.7 |
| E8 | A linear readout of additively driven state cannot transform (s + o mod 8); multiplicative interactions can | [OBS] | Rev13 report |
| E9 | Without a binding operator, 9 architectures plateau at the key-blind ceiling on binding (0.5625 / 0.4121) | [OBS] | Rev13 report |
| E10 | Bind-write + unbind-readout binds: binding4 0.997 on 5 fresh seeds vs 0.41 for 9 other models; removing either operator returns it to the ceiling; phase scramble costs 0.45, amplitude scramble costs nothing | [OBS] | Rev13.1 confirmation report |
| E11 | Rotation helps on frequency-carrying tasks | [OPEN] | §8.8 |
| E12 | Adaptive topology, functional organization, higher-order structure help | [OPEN] | Stage 2–3 |
| E13 | Coupling init 0.5/√N gives initial one-step Jacobian radius ≈ 1.10; 0.2/√N gives ≈ 1.03 | [OBS] (analysis, 20 draws) | §5.2 |
| E14 | Unbind makes transformation reliable but not necessary (transform20 seed reliability 5/5 with unbind, 3/5 without) | [OBS] | Rev13.1 report (C3 failed) |
| E15 | The rotation laws at readout time are algebraic identities, not findings | [LIT] (algebra) | §11.3 |
| E16 | With unbind by the last token only, single-hop composition (key then operator) sits at 0.51–0.53: the readout is key-blind when the operator comes last | [DEV] | §21.2 |
| E17 | A query register with gate bias +4 (saturated, σ′ ≈ 0.018) reaches only 0.60–0.79. With the gate forced shut on operators (oracle, diagnostic only) the same model reaches 1.000: the readout is sufficient and the gate is the bottleneck | [DEV] | §21.2 |
| E18 | Gate bias sweep {+2, +1, 0, −1, −2}: composition 0.81 / 0.94 / 0.96 / **1.000 ×3** / 0.998. A preservation-biased start (−1) is best and causes no regression elsewhere | [DEV] | §21.2 |
| E19 | Conventional recurrent models (GRU, chrono-GRU, bigram GRU, LRU) do not bind (pair-correct 0.03–0.06); the multiplicative GRU barely does (0.08–0.13) | [DEV] | §21.2 |
| E20 | The bilinear-write fabric binds as well as the phasor fabric (pair-correct 0.97–0.99 vs 0.98–1.00) | [DEV] | §21.2 |
| E21 | A GRU given the same multiplicative write and query operators also binds (pair-correct up to ≈ 0.98 at its own best LR), and so does a real-valued bilinear recurrence | [DEV] | §21.3 |
| E22 | **Context control needs more than token identity.** On role-conflict, the token gate G0 scores 0.64–0.77; the state gate G1 0.997–0.998 and the relational gate G2 0.991–0.999. On kk, G0 0.97–0.99, G2 0.97–0.98, G1 0.62–0.98 (one weak seed) | [DEV] | §21.3 |
| E23 | **On binding and composition at this scale, the fabric's own ingredients are not needed.** The dynamics-free FHRR memory (0.989–1.000 pair-correct; compose 0.997–1.000; role 0.986–0.991), the coupling-free fabric (0.993–0.998; 0.999–1.000) and ω = 0 (0.997–1.000; 0.999–1.000) all match GX. A frozen random fabric loses a little binding (0.93–0.96). Stage-1 tasks therefore cannot show a substrate advantage | [DEV] | §21.3 |
| E24 | **Hard limits.** Every gate mode fails chains of 4 and 8 operators (0.12–0.25; floor 0.125), 16 and 64 distractors (0.50–0.56; 0.12–0.36), the 40-step pipeline (0.31–0.38), held-out operator pairs (0.23–0.30 against 1.000 in distribution), chain 1–2 → 4 (0.13–0.16) and recall 120 → 240 (0.00–0.76, seed-dependent). On distractors the query register drifts (operator-step drift 0.57–0.83): content tokens overwrite it | [DEV] | §21.3 |
| E25 | **Joint training.** One core6 checkpoint (3,000 steps): G1 mean 0.954–0.980 (compose 0.997–0.998 both orders; recall and transform 1.000; binding4 pair-correct 0.81–0.88; transform_perm 0.78–0.99); G0 0.877–0.886; bilinear-write fabric 0.825–0.846; one-layer transformer 0.699–0.710 | [DEV] | §21.3 |
| E26 | **Capacity curves (1 seed) show no phasor advantage.** Pair-correct at N = 8/16/32/64, P = 8: GX 0.568/0.769/0.911/0.976; bilinear 0.514/0.648/0.869/0.958; real bilinear 0.577/0.822/0.983/0.980. At LR-tuned matched size, the bind-GRU reaches binding4 pair-correct 0.954–0.977 and the multiplicative GRU 0.567–0.776; the plain GRU and one-layer transformer stay at 0.006–0.042 | [DEV] | §21.3 |

**Reading of E19–E26.**
- Binding and single-hop composition come from a **multiplicative write plus a matching unbind**. The phasor code is one compact implementation; real bilinear vectors, a GRU given the same operators, and a memory with no dynamics do the same (E20, E21, E23, E26).
- Context control needs a gate that sees state or relations, not just the current token (E22).
- The fabric's distinctive ingredients (dynamics, coupling, rotation) are **not exercised** by the Stage-1 core tasks (E23). They can only earn credit on tasks the core suite does not contain: holding information through interference, iterated transformation, length generalization, frequency structure and joint learning (E24, E25). Those are now the decisive tasks.
- The current architecture **fails** iterated operators, distractor-robust holding, held-out operator combinations and length extrapolation (E24). These are open problems, not tuning gaps: no mechanism in §5 composes more than one transformation or protects the query register from content tokens.

## 4. State and notation

$$\mathcal F_t=(V,\;G_t,\;z_t,\;\rho_t,\;f_t,\;q_t,\;\Theta_t,\;M_t)$$

| Symbol | Meaning | Shape | Stage |
|---|---|---|---|
| $V$ | unit population, fixed size $N$ | index set | CORE |
| $z_t$ | unit states | $\mathbb C^N$ | CORE |
| $\rho_t$, $f_t$ | context register and its frame | $\mathbb C^N$ | CORE |
| $q_t$ | query register | $\mathbb C^N$ | CORE |
| $G_t=(A,g_t)$ | permitted mask and active coupling gates | $\{0,1\}^{N\times N}$, $[0,1]^{N\times N}$ | STAGED (dense until Stage 2) |
| $\Theta_t$ | learned parameters | | CORE |
| $M_t$ | registry of consolidated structures | set | STAGED (Stage 4) |
| $x_t$ | input token, vocabulary $\mathcal V$, $t=0..T$ | integer | |
| $\odot$, $\bar z$, $\lvert\cdot\rvert$ | elementwise product, conjugate, elementwise modulus | | |
| $v^{\mathbb R}$ | real coordinates $[\mathrm{Re}\,v,\mathrm{Im}\,v]$ of a complex vector | $\mathbb R^{2N}$ | |

Units have no predetermined semantic role; specialization must be shown by intervention (§14).

**Reset at sequence boundaries.** $z_0^-=0$, $\rho_0=\mathbf 1$, $f_0=\mathbf 1$, $q_{-1}=0$. State persists within a sequence and is reset between sequences.

## 5. Primitive [CORE]

### 5.1 One-step transition (canonical)

For input $x_t$, $(z_{t-1},\rho_{t-1},f_{t-1},q_{t-1})\mapsto(z_t,\rho_t,f_t,q_t)$ is computed in this order.

1. **Context register and write** (§5.3). For $t\ge1$:
   $$a_t=\sigma\!\big(u_a^\top[B[x_{t-1}]^{\mathbb R},B[x_t]^{\mathbb R}]+b_a\big),\qquad \rho_t=(1-a_t)\rho_{t-1}+a_t\,e^{\mathrm i\phi[x_{t-1}]}.$$
   Frame: $f_{t,i}=\rho_{t,i}/\lvert\rho_{t,i}\rvert$ if $\lvert\rho_{t,i}\rvert\ge\rho_{\min}$, else $f_{t,i}=f_{t-1,i}$. Write: $w_t=B[x_t]\odot f_t$ (so $w_0=B[x_0]$).
2. **Query register** (§5.4):
   $$c_t=\sigma\big(\mathrm{gate}(x_t,q_{t-1},z_{t-1})\big),\qquad q_t=(1-c_t)\,q_{t-1}+c_t\,e^{\mathrm i\phi[x_t]}.$$
3. **Coupling operator** (§6): $\widetilde C_t=\mathrm{Mask}_{\text{top-}k}(A\odot g_t\odot C)$. At Stage 1, $A=\mathbf 1$, $g=1$, no mask.
4. **$K$ substeps of a split integrator**, from $z\leftarrow z_{t-1}$:
   1. exact rotation $z\leftarrow e^{\mathrm i\omega\Delta t}\odot z$;
   2. radial, coupling and drive $z\leftarrow z+\Delta t\big[(\mu-\beta\odot\lvert z\rvert^2)\odot z+\widetilde C_tz+w_t\big]$;
   3. projection (variant N only) $z\leftarrow z/\max(\lvert z\rvert,\epsilon)$.

   The result is $z_t$.
5. After the last input, $K_{\text{think}}$ optional input-free steps run with $w=0$ and both registers held.

**Why exact rotation.** Forward Euler on the rotation grows $\lvert z\rvert$ by $\sqrt{1+\omega^2\Delta t^2}$ per substep, which confounds rotation with growth (E7) [LIT: IMEX schemes as in coRNN, LinOSS].

**Symmetry.** Step 4 commutes with a global phase $z\mapsto e^{\mathrm i\alpha}z$ when $w_t$ is rotated by the same α. This U(1) equivariance makes the readout-time rotation laws identities (§11.3).

### 5.2 Parameters and initialization

| Parameter | Parameterization | Init | Notes |
|---|---|---|---|
| $\mu\in\mathbb R^N$ | free | 0 | neutral growth |
| $\beta\in\mathbb R^N_{>0}$ | softplus(raw) | raw 0.5413 (β = 1) | saturation |
| $\omega\in\mathbb R^N$ | free, or frozen 0 | U(0.5, 3) | §5.7 |
| $C\in\mathbb C^{N\times N}$ | real, imaginary parts | N(0, (0.2/√N)²) each | initial Jacobian radius ≈ 1.03 (E13); rerun the §5.6 test when $N$ or $k$ changes |
| $B\in\mathbb C^{\lvert\mathcal V\rvert\times N}$ | real, imaginary parts | N(0, 1) | input codes |
| $\phi\in\mathbb R^{\lvert\mathcal V\rvert\times N}$ | angles | U(0, 2π) | binding and query codes |
| $u_a$, $b_a$ | context gate | 0, +4 ($a\approx0.98$) | near the previous-token prior |
| $u_c$, $b_c$ | query gate | 0, **−1** ($c\approx0.27$) | preservation-biased, unsaturated (E17, E18) |
| $\epsilon_q$ | query normalization | 0.1 [PLACEHOLDER] | §5.5 |
| $\Delta t$, $K$ | fixed | 0.1, 2 | declared in every report |

### 5.3 Context register and bind-write

The context gate $a_t$ is a **scalar**: one context per step, matching FHRR's binding of a whole value to a single key. $a\equiv1$ is the previous-token prior and a declared arm ("prev").

**Cancellation rule (normative).** The register mixes unit phasors, so a per-unit modulus can shrink (gate 0.5 at 180° gives $\lvert\rho_i\rvert=0$). The frame falls back to its previous value below $\rho_{\min}=0.1$ [PLACEHOLDER]. The switch passes no gradient through the fallback branch. Calibration: sweep {0.01, 0.05, 0.1, 0.2} on validation; choose the smallest value whose binding P = 4 pair-correct is within 0.01 of the best. Log the per-sequence fallback rate and test whether it predicts error (benign vs pathological cancellation).

**Bind-write** $w_t=B[x_t]\odot f_t$ writes each input rotated into the frame of its context (FHRR binding).

**Limit.** The register can *hold* a context across a gap but cannot *select* among earlier contexts by content. Its gate sees only $x_{t-1}$ and $x_t$ (§20.3).

### 5.4 Query register and gate modes

The query register is a gated moving average of the phasor codes of incoming tokens. It learns *which* recent token is the query, so the query need not be the last token. When the gate closes, $q$ is preserved exactly; this is already the residual form $q_t=q_{t-1}+c_t(e^{\mathrm i\phi[x_t]}-q_{t-1})$.

**Gate modes** (matched parameters within 15%; every mode starts at $c=\sigma(b_c)$ because $u_c=0$):

| Mode | Gate input | Can it… |
|---|---|---|
| **G0 token** (ablation) | $B[x_t]^{\mathbb R}$ | classify tokens only: the same token always gets the same gate value |
| **G1 state** (default) | $[B[x_t]^{\mathbb R},\,q_{t-1}^{\mathbb R},\,z_{t-1}^{\mathbb R}]$ | condition on held query and fabric state |
| **G2 relational** | $[(B[x_t]\odot\bar q_{t-1})^{\mathbb R},\,z_{t-1}^{\mathbb R}]$ | condition on the relation between incoming content and held context |

**Default: G1 (state).** Development selected it (E22, E25): G0 fails role-conflict, and G1 is best on role-conflict and on joint training. G2 is the declared alternative (more consistent on kk) and is carried as an arm into 1b.0, whose preregistration fixes the final choice. G0 remains an ablation.

**Initialization rule.** A gated register that must hold information starts preservation-biased and unsaturated: $\lvert b\rvert\le2$, $\sigma(b)\le0.5$. A saturated start ($b=+4$, σ′ ≈ 0.018) prevented learning in development (E17).

### 5.5 Readouts

$$\hat v_T=z_T\odot e^{-\mathrm i\phi[x_T]}\ \text{(Hk)},\qquad \tilde q_T=q_T/\sqrt{\lvert q_T\rvert^2+\epsilon_q^2},\qquad \hat u_T=z_T\odot\overline{\tilde q_T}\ \text{(Hq)},\qquad \hat u'_T=\hat u_T\odot e^{-\mathrm i\phi[x_T]}.$$

| Readout | Features | Use |
|---|---|---|
| activation | $z_T^{\mathbb R}$ | baseline |
| Hk (unbind by last token) | $\hat v_T^{\mathbb R}$ | binding, transformation |
| Hq (unbind by query register) | $\hat u_T^{\mathbb R}$, $\hat u'^{\mathbb R}_T$ | composition, query not last |
| relational | $Q_{ij}$ on top-k edges | diagnostic only: invariant to common rotation by construction, never evidence |
| **default** | activation ⊕ Hk ⊕ Hq (8N real features) | Stage 1 |

The output is $y_T=W_o\,\mathrm{features}+b_o$. The smooth normalization in $\tilde q$ makes an uncertain query unbind weakly rather than wrongly. All unbind codes are unit-modulus or smoothly normalized; any future unbind by a non-unit code must state whether it uses $\bar c$ or $c^{-1}$.

### 5.6 Stability and neutrality monitoring (canonical)

**Jacobian.** $J\in\mathbb R^{2N\times2N}$ is the one-input-step Jacobian in real coordinates, by automatic differentiation through §5.1 step 4. Real coordinates are required because the dynamics are not holomorphic. $\varrho(J)$ is its spectral radius.

**Synchrony.** With $\mathcal A_t=\{j:\lvert z_{t,j}\rvert>10^{-4}\}$, $N'=\lvert\mathcal A_t\rvert\ge2$: $r(t)=\lvert\frac1{N'}\sum_{j\in\mathcal A_t}e^{\mathrm i\arg z_{t,j}}\rvert$, with random-phase baseline $1/\sqrt{N'}$, and the amplitude-weighted version beside it.

| Check | Rule | When | Action |
|---|---|---|---|
| neutral init | $\varrho(J)\in[0.95,1.05]$ at $z=0$ and on 10 short random trajectories | before training | fails the run |
| divergence | NaN, or $\max\lvert z_i\rvert>10^3$ | every sequence | run counted as failure, rows kept |
| drift | $\varrho(J)$ every 100 training steps | training | logged |
| trained memory type | spectrum and fixed points on blank-period trajectories | after training | reported |
| mask-flip spikes | $\varrho(J)$ on steps where a top-k mask flips, 1% sample | Stage 2 | logged |
| plasticity guard | revert a structural change if $\varrho(J)\notin[0.9,1.1]$ or validation loss worsens > 2% within $S_{\text{rev}}$ | Stage 2 | revert |
| synchronization | warning $r>0.5$ over half a sequence; collapse $r>0.9$ [PLACEHOLDER] | evaluation | log only until calibrated in Stage 2 |

### 5.7 ω-stability design (Stage 1b)

Recall120 as a 2 × 2 × 2 factorial: integrator {Euler, exact} × coupling init {0.5/√N, 0.2/√N} × ω {learnable, 0}.

**Metric.** In each (integrator, init) cell, $D_{\text{cell}}$ is the mean paired difference in **per-seed accuracy**, ω learnable minus ω = 0, with a paired-bootstrap CI. "≈ 0" is TOST equivalence within ±0.10; "> 0" means the CI excludes 0. At least 20 seeds per arm; the final count is set from 1b.0 variance for 80% power.

| Exact + 0.2 | Exact + 0.5 | Euler + 0.2 | Conclusion |
|---|---|---|---|
| ≈ 0 | > 0 | — | E7 was init growth; ω not needed for stability |
| ≈ 0 | ≈ 0 | > 0 | E7 was Euler growth; ω not needed |
| ≈ 0 | ≈ 0 | ≈ 0 | E7 does not replicate |
| > 0 | any | any | learnable ω aids optimization at a neutral init (a training claim, not H2b) |
| neither | any | any | inconclusive (the most likely outcome): keep ω learnable as the conservative default, claim no mechanism, run H2b independently |

E7 is relabeled only by rows 1–4.

**Rotation policy.** No dynamical role for rotation is claimed until H2b is decided. If H2b fails and §5.7 shows ω is not needed, ω is fixed at 0 and rotation survives only as the bind/unbind operator.

### 5.8 Re-entrant query [STAGED, Stage 3]

The first mechanism in which an internally generated representation drives the next computation; needed for two-hop retrieval. After the query step, $p=\mathrm{softmax}(W_k\,\mathrm{features}(z_T))$ over keys, then
$$u=\sum_kp_k\,e^{\mathrm i\phi[k]},\qquad \hat f=u/\sqrt{\lvert u\rvert^2+\epsilon_u^2},\qquad \hat v'=z_{T+1}\odot\overline{\hat f},\qquad\epsilon_u=0.1\ \text{[PLACEHOLDER]}.$$
A convex combination of angles is not used (it fails at the 0/2π wrap). Gradients flow through the softmax; a straight-through hard variant is declared and never mixed within a run. $\lvert u\rvert$ is logged as confidence. Control: the same model given the intermediate key explicitly. The query register (§5.4) is the Stage-1 precursor: it holds an input-supplied code, where §5.8 holds an internally decoded one.

## 6. Coupling, routing and topology

$$\widetilde C_t=\mathrm{Mask}_{\text{top-}k}(A\odot g_t\odot C)$$

| Mechanism | What changes | Timescale | Stage |
|---|---|---|---|
| parameter learning | strengths $C$ | medium | CORE |
| dynamic routing | gates $g_t$ | fast | STAGED (2) |
| structural plasticity | mask $A$ | slow | STAGED (2) |

Routing is not structural learning; structural learning requires a persistent change to $A$.

**Gate families (Stage 2), compared at matched parameters:** static $g=1$; state-conditioned $g_{ij}=\sigma(f_\eta(z_i,z_j))$; relational $g_{ij}=\sigma(f_\eta(Q_{ij}))$. The query-gate modes G1/G2 (§5.4) are the Stage-1 test of the same state-vs-relation question at small scale.

**Top-k budget** (default $k=8$ [PLACEHOLDER]). Keep the $k$ largest gate scores per row (ties by lower index). Gradient flows through kept gates; dropped entries get zero; a straight-through variant is declared, never mixed. Log edge turnover and mask flips between adjacent input steps.

**Coupling ablation (Stage 1).** A coupling-free fabric ($C\equiv0$, independent units) is a required control (§9). If it matches the coupled fabric, the Stage-1 fabric is a collection of independent geometric memory units, and no fabric-level computation is claimed.

## 7. Learning, plasticity, collective modes, consolidation

### 7.1 Objective and timescales

$\mathcal L=\mathcal L_{\text{task}}$ (cross-entropy) in learnability experiments. Later, $\mathcal L+\lambda_c\hat C_{\text{compute}}+\lambda_m\hat C_{\text{memory}}+\lambda_s\hat C_{\text{structure}}$; hard limits are runtime-enforced. Optimizer defaults: Adam, LR grid {1, 3, 10}·10⁻³ selected per arm (§12), clip 1.0, batch 64, no weight decay on $\mu,\beta,\omega,C$.

| Timescale | Update | Schedule |
|---|---|---|
| fast | §5.1 | every input step |
| medium | $\Theta\leftarrow\Theta-\eta\nabla\mathcal L$ | every batch |
| slow | $A\leftarrow\mathcal P(A,\mathcal H)$ | every $S$ steps, Stage 2+ |

### 7.2 Structural plasticity [STAGED, Stage 2]

- **Trace** over a candidate pool (active edges plus $k$ random inactive candidates per row, resampled each slow step): $e_{ij}\leftarrow\mathrm{clip}(\rho_e e_{ij}+\overline{\mathrm{Re}(z_i\bar z_j)},\pm e_{\max})$, $\rho_e=0.99$, $e_{\max}=10$ [PLACEHOLDER]. Correlation alone is never usefulness.
- **Utility** $U_{ij}$: validation-loss increase when masked, estimated by gradient × weight with periodic exact checks.
- **Replacement per row per slow step:** remove up to $r=1$ lowest-utility active edges outside their grace period; add the same number of highest-$\lvert e\rvert$ candidates (fixed budget); new $C_{ij}=0$, which still receives gradient; protect for $S_{\text{rev}}$ steps; log every change with its reversal.
- **Guard** §5.6; every change, including reverted ones, is charged to the ledger.

### 7.3 Collective modes and diagnostics (analysis only)

Structural modes (Laplacian of $\lvert C\rvert+\lvert C\rvert^\top$; connection Laplacian of $(C+C^\dagger)/2$); dynamical modes (local Jacobian, DMD); candidate collective variables $q_k(t)=\Phi_k(z_t)$ logged from Stage 2 for the autonomy test; participation ratio against an untrained baseline; $r(t)$; phase-locking values; state energy $\sum\lvert z_i\rvert^2$. "Harmonic" is reserved for demonstrated integer frequency ratios.

### 7.4 Consolidation [STAGED, Stage 4]

A functional structure $\mathcal C=(V_c,E_c,\Theta_c,\mathcal I_c)$ becomes a consolidation candidate when it shows reproducible contribution across seeds, causal importance against size- and variance-matched nulls, reuse across contexts, generalization, and positive value $V(\mathcal C)=\mathbb E[\sum_h\gamma^h\Delta U_h]-C_{\text{maint}}>0$. Consolidation freezes its parameters and protects its edges, reversibly, with scheduled re-qualification. $M_t$ shares no entries with any symbolic procedure library.

## 8. Tasks (canonical)

Vocabulary of 22 tokens: values 0–7, keys 8–15, BLANK 16, QUERY 17, operators 18–21. Targets are values 0–7. Data seeds are separate from model seeds. Code: `osc/osc/tasks15.py` (rev14 generators in `tasks14.py` are reused unchanged).

### 8.1 Core capability tasks

| Task | Definition | Floor |
|---|---|---|
| recall(D) | symbol, D blanks, QUERY → symbol; D = 120 (gated), 240 (H2a) | 1/8 |
| binding(P) | P (key, value) pairs, distinct keys and values, QUERY, key → value; P ∈ {1..8}; swap-twin generator | accuracy 1/P; pair-correct per §11.2 |
| transform(D) | s, D blanks, QUERY, operator o → (s + o) mod 8 | 1/8 |
| transform_perm(D) | s, D blanks, QUERY, o₁, o₂ → $\pi_{o_2}(\pi_{o_1}(s))$; the 4 fixed permutations pairwise non-commuting | 1/8 |
| compose (key_op) | 2 pairs, QUERY, key, operator → (value + o) mod 8 | 1/8 |
| compose (op_key) | 2 pairs, QUERY, operator, key → (value + o) mod 8 | 1/8 |

### 8.2 Ordering and chains

| Task | Definition | What it tests |
|---|---|---|
| chain(k) | 2 pairs, QUERY, key, $o_1..o_k$ → (value + Σo) mod 8; k ∈ {1, 2, 4, 8} | holding the key through several operators |

### 8.3 Control tests

| Task | Definition | What it tests |
|---|---|---|
| distract(D) | 2 pairs, QUERY, key, D distractors (BLANK or value tokens, p = 0.5), operator; D ∈ {4, 16, 64} | holding the key through irrelevant content |
| kk | 3 pairs, QUERY, key_a, key_b, operator → value(key_b) + o | updating on a second key |
| **role** | [flag], 3 pairs, QUERY, key_a, key_b. flag = OP0 → value(key_a); flag = OP0+1 → value(key_b) | **same token, different role**: whether to update on key_b depends on context, not token identity |

### 8.4 Interleaved operations

| Task | Definition |
|---|---|
| pipeline(D) | 3 pairs, D blanks, QUERY, key, operator → (value + o) mod 8: bind, hold, retrieve and transform in one sequence; D = 40 |

### 8.5 Generalization (train and evaluation distributions differ)

| Task | Train | Evaluate |
|---|---|---|
| tp_heldout | transform_perm without operator pairs H = {(0,1), (1,2), (2,3), (3,0)} | only pairs in H |
| recall 120 → 240 | delay 120 | delay 240 |
| chain 1–2 → 4 | k ∈ {1, 2} | k = 4 |

Validation data come from the **training** distribution, so selection never sees the evaluation distribution.

### 8.6 Joint training

One checkpoint is trained on a round robin of tasks, one task per batch, and evaluated on each. Set **core6** = {recall120, binding4, transform20, transform_perm20, compose key_op, compose op_key}. Validation selects the checkpoint on the mean validation accuracy over the set. The single-task models are the reference.

### 8.7 Capacity and limit sweeps

| Dimension | Grid |
|---|---|
| binding pairs P × fabric units N | P ∈ {2, 4, 6, 8} × N ∈ {8, 16, 32, 64} |
| recall delay | 120, 240, 480, 960, 1,920 |
| operator chain length | 1, 2, 4, 8, 16 |
| distractor count | 0, 4, 16, 64, 256 |
| training budget | 100, 300, 1,000, 3,000 steps |

**Capacity boundary.** $P^*(N,\epsilon)=\max\{P:\text{pair-correct}(N,P)\ge1-\epsilon\}$, reported per model; $S^*(P)$ is the minimum number of state reals reaching pair-correct ≥ 0.8. P > 8 needs a larger key/value vocabulary, which is a declared task extension, not a change to these tasks.

### 8.8 Frequency tasks (H2b, Stage 1c)

Sinusoid frequency discrimination; cue-free interval timing; continuous-signal delay and reconstruction. Specified in the Stage-1c preregistration.

### 8.9 Later-stage tasks

- **two-hop** [Stage 3]: k→k′, k′→v, QUERY, k → v, with the re-entrant query (§5.8).
- **latent rehearsal**: any task with $K_{\text{think}}\in\{0,4,16\}$; every baseline gets the same steps.

The original `binding` task (values drawn with replacement, key-blind ceiling 0.4121) is retired for gating.

## 9. Controls, ablations and matching (canonical)

### 9.1 Mechanism-isolation ladder

Each rung removes or replaces one ingredient. Every rung gets the same query register and readout family where the ingredient allows, so that the comparison isolates one thing.

| Code | Model | Question it answers |
|---|---|---|
| GX | reference fabric (§5) | — |
| C-BIL | same fabric, phasor bind replaced by a learned complex bilinear write $W[x_{t-1}]\odot B[x_t]$, same query register | is *phasor* binding specifically needed? |
| C-RBIL | real-valued bilinear recurrence: state $\mathbb R^{2N}$, write $W[x_{t-1}]\odot B[x_t]$, unbind $h\odot U[x_T]$, real query register | is complex geometry needed? |
| C-BGRU | GRU core given the same real bilinear write and query operators | is the oscillator primitive needed? |
| C-FHRR | phasor bind and unbind with no dynamics ($z\leftarrow z+w$) | is recurrent dynamics needed? |
| A-COUP | GX with $C\equiv0$ (independent units) | is collective interaction contributing? |
| A-FROZ | GX with frozen random $C,\omega,\mu,\beta$, learned codes and readout | does the fabric itself need to learn? |
| A-OMEGA | GX with ω = 0 | does rotation contribute dynamically? |
| A-NQ | GX without the query register (rev14) | is the query register needed? |
| C-TF | one-layer causal transformer, sinusoidal positions, last-token readout | how competitive is the whole system? |

### 9.2 Conventional baselines

GRU (default and chrono-initialized), IRNN, ORNN, LRU block (complex diagonal recurrence, ring init $\lvert\lambda\rvert\in[0.9,0.999]$, residual, MLP readout), bigram-input GRU, multiplicatively gated GRU. Optional: expRNN, coRNN, LinOSS.

### 9.3 Other ablations

No bind ($w=B[x_t]$), no unbind, previous-token register ($a\equiv1$), unit modulus (variant N), relational-only readout, gate modes G0/G1/G2.

**Analytic reference:** the FHRR capacity curve for $N$ units and $P$ pairs.

### 9.4 Matching

- parameters within 15% of the target, 7,256 (§18); capacity sweeps report parameters and state reals at each $N$;
- state reals reported for every model, plus a state-reals-matched arm in gated comparisons;
- the same step budget, LR grid, clipping and checkpoint rule for every model (§12).

## 10. Hypotheses

**Thresholds (gated runs, ≥ 10 seeds).** "≥ x" on accuracy means both: the mean over seeds is ≥ x, and seed reliability is ≥ 0.9 at x (9/10 at 10 seeds, 18/20 at 20). Descriptive runs (≤ 5 seeds) report fractions and are never called passes.

### 10.1 Stage 1b gated hypotheses (kept narrow)

| | Test | Gate |
|---|---|---|
| H1 learnability | recall(120), transform(20), binding P ∈ {1..4}, compose (both orders) | ≥ 0.99 on recall and transform; pair-correct ≥ 0.90 for each P; ≥ 0.95 on each compose order |
| H3 relational binding | binding(P); (a) pair-correct ≥ 0.8 at P = 4; (b) $S^*(4)\le$ the best conventional $S^*(4)$; (c) in-distribution swap ≥ 0.8 vs an unqueried-key control; (d) phase scramble upper 95% bound ≤ $(1/P)^2$, amplitude-scramble cost upper bound ≤ 0.05 | all four |
| H3e substrate vs prior | GX vs the **best rung of §9.1** (C-BIL, C-RBIL, C-BGRU, C-FHRR) on binding P = 4 pair-correct **and** on the capacity boundary $P^*(N, 0.05)$ at $N$ = 16. *Best* = highest validation score, chosen before the sealed test | **advantage**: CI lower bound of (GX − best) > 0 and difference ≥ δ (0.05 pair-correct; 1 pair on $P^*$). **Equivalence**: TOST within ±δ → the capability is credited to the multiplicative operator, not the substrate. Otherwise inconclusive |
| H7 transformation and composition | transform_perm in-distribution; tp_heldout; chain 1–2 → 4 | ≥ 0.95 on held-out |
| H-CTRL context control | role and kk (§8.3) with the default gate mode (G1), G2 as declared arm | ≥ 0.95 on both; G0 reported as ablation |

**Ceiling warning.** If GX and the best rung both reach ≈ 1.0 on binding P = 4, a δ advantage there is impossible by arithmetic, and H3e is decided by the capacity boundary.

**H3 details.** (a) is absolute because 0.8 is far above every floor. (c) inserts another value's code into key k's frame mid-sequence; the output changes to the predicted value in ≥ 0.8 of trials, against inserting the same code into an unqueried key's frame. (d) is floor-relative because it is a scramble test.

### 10.2 Later gated hypotheses

| | Test | Gate | Stage |
|---|---|---|---|
| H2a geometric memory | vs chrono-GRU, IRNN, ORNN, LRU **beyond plain recall**: distractors, 2× extrapolation, multi-item capacity | CI of the paired difference > 0 | 1b (reported) / 1c (gated) |
| H2b rotation | exact-rotation ω sweep vs ω = 0 on frequency tasks | as H2a | 1c |
| H-JOINT joint learning | one core6 checkpoint vs single-task models; GX vs best rung | joint ≥ 0.95 on every task; the difference to single-task is non-inferior within 0.03 | 1d |
| H-INT interleaving | pipeline and held-out combinations of learned operations | ≥ 0.95 | 1d |
| H5 structural utility | factorial: simple effect of adaptivity on the geometric substrate, $J_{G1}-J_{G0}$ | CI excludes 0 and the effect ≥ m₅ | 2 |
| H6 joint utility | interaction $\Delta=(J_{G1}-J_{G0})-(J_{C1}-J_{C0})$ | CI excludes 0 and Δ ≥ max(m₆, 0.25·max main effect) | 2 |

H5/H6 factorial: {conventional, geometric} × {fixed, adaptive}, ≥ 10 seeds per cell; $J$ is held-out accuracy, or proxy FLOPs at equal accuracy; m₅ = m₆ = +0.05 accuracy or 10% fewer proxy FLOPs [PLACEHOLDER], fixed in the Stage-2 preregistration.

### 10.3 Development tracks (reported, never gated)

These run on dev seeds in parallel with the narrow 1b confirmation and feed the 1d and Stage-2 preregistrations:
- T-CAP capacity and limit curves (§8.7);
- T-JOINT joint training and interleaving (§8.4, §8.6);
- T-GATE gate modes and gate instrumentation (§5.4, §13);
- T-LADDER the full mechanism-isolation ladder on every task (§9.1);
- **T-LIMIT** mechanisms for the E24 failures, each tested first against the ladder: (i) iterated transformation, by letting operator tokens act multiplicatively on the held query or on the fabric state (re-entrant transformation) rather than only at readout; (ii) protecting the query register through content, by a gate conditioned on the relation to the held query (G2) trained with distractors; (iii) held-out operator combinations, by training on operator chains so that combination is learned as composition rather than memorized pairs; (iv) length extrapolation, by checking memory type (§5.6) and training at mixed delays.

### 10.4 Reported, not gated

**H4 economy:** gains under §9.4 matching, per proxy FLOP and per state real. Gated at Stage 5.

## 11. Metrics and definitions

### 11.1 Metrics

- **Performance:** single-attempt accuracy; pair-correct; seed reliability (fraction of seeds at threshold, Wilson interval); loss; time-to-threshold; learning-curve AUC; held-out lengths and combinations.
- **Capacity:** $P^*(N,\epsilon)$, $S^*(P)$.
- **Resources:** parameters, state reals, proxy FLOPs (§15), active edges, wall time, peak memory.
- **Dynamics:** §7.3 diagnostics, Jacobian spectrum, stability failures, context-register fallback rate.
- **Control (§13):** gate values by token category, gate slope, gate-gradient norm, query drift, $\lvert q\rvert$, learned-vs-oracle gap.
- **Organization (Stage 2+), each shown causally:** edge turnover and mask flips; recurrence of structures across contexts; selectivity and overlap; utility per active resource; forgetting; consolidation benefit against cost.

### 11.2 Pair-correct and floors

On a swap-twin pair (identical inputs except two pairs' values exchanged), the score is 1 only if both twins are answered correctly.

| Floor | Value |
|---|---|
| deterministic key-blind model | 0 |
| uniform guess among shown values | $(1/P)^2$ |
| uniform guess over all 8 values | 1/64 |

### 11.3 Overlap and rotation laws

**Overlap.** $\kappa=\langle c(v),\hat v\rangle/(\lVert\hat v\rVert\lVert c(v)\rVert)=a+\mathrm ib$, $s=\mathrm{Re}\,\kappa$; $c(v)$ is the mean unbound state for value $v$; prototype alignment $\lvert b\rvert/\lvert\kappa\rvert$ is reported.

**Rotation laws (implementation checks, not evidence; E15).** At readout time: (1) state rotated by θ gives $\kappa\to e^{\mathrm i\theta}\kappa$; (2) state and query code rotated together leave $\hat v$ unchanged; (3) key and value codes rotated by α before binding give $\kappa\to e^{2\mathrm i\alpha}\kappa$. Laws 1–2 are identities of the readout for any parameters; they are unit tests. The mid-sequence versions are empirical and reported as a measure of absolute-phase dependence.

## 12. Methods and statistics (canonical)

**Seeds and intervals.** ≥ 5 seeds for descriptive results, ≥ 10 for gates, ≥ 20 for §5.7. Gates use 95% paired-bootstrap CIs of differences.

**Selection rule.** Every model and every arm runs the same LR grid and selects its own LR on validation; the evaluated checkpoint is the best-validation one, by the same rule for every arm. Paired comparisons pair by seed (same init and data order); each arm keeps its own LR and checkpoint. Validation data come from the training distribution (§8.5).

**Mechanism gates** state their type in advance: *necessary* (the ablated model fails on every seed) or *reliability* (the ablated model's seed reliability falls by a stated amount, judged on Wilson intervals).

**Floor claims** use a one-sided bound: the upper 95% bound ≤ floor + a preregistered margin. A CI that merely contains a floor shows nothing.

**Equivalence and non-inferiority** use TOST with margins stated in advance.

**Probing.** Decodability is not use; every representational claim needs an intervention.

**Autonomy test for collective variables.** Predict $q_{t+1}$ from $(q_t,u_t)$ against persistence, input-only, random-projection, PCA, DMD and full-state baselines, same predictor class, held-out skill at several horizons.

**Development discipline.** Dev seeds are 100–102. Any number chosen on them is optimistic by construction and is reported as [DEV]. Architecture changes made during development are recorded in §21 with the data that drove them, and require a new preregistration.

**Reporting.** Every report declares: integrator, rotation arm, init scale, gate mode, clipping, the LR grid and selected LRs, and the floor beside every number.

## 13. Instrumentation

| Signal | Definition | Logged |
|---|---|---|
| gate by category | mean $c_t$ over value, key, blank, query and operator tokens | every evaluation |
| gate slope | mean $c_t(1-c_t)$; saturation if < 0.05 | every evaluation |
| gate-gradient norm | $\lVert\nabla(u_c,b_c)\rVert$ at steps 1, 10, 100 and final | training |
| query drift | $D_t=1-\mathrm{Re}\langle q_t,q_{t-1}\rangle/(\lVert q_t\rVert\lVert q_{t-1}\rVert+\epsilon)$ on operator steps; target ≤ 0.01 where the query must be held | every evaluation |
| query modulus | $\lvert q_T\rvert$; cancellation if small | every evaluation |
| learned vs oracle gap | accuracy with the learned gate minus accuracy with the gate forced by task semantics (diagnostic only; never a model) | dev |
| register fallback rate | §5.3 | every evaluation |
| $\varrho(J)$, divergence | §5.6 | per §5.6 |

## 14. Interventions

| Intervention | Question | Control |
|---|---|---|
| per-unit random phase | is direction behaviorally relevant? | amplitude scale ×U[0.5, 1.5] |
| rotation laws | implementation check; phase dependence | — |
| in-distribution swap | does the model use what it stores? (H3c) | same code into an unqueried key's frame |
| gate clamp (open / shut) | is the query register causally used? | clamp on non-query tokens |
| state reset mid-sequence | does temporal continuity matter? | — |
| ω = 0 retrained | does rotation contribute dynamically? | exact rotation in both arms |
| coupling removed (A-COUP) | is collective interaction used? | — |
| freeze routing / plasticity | does reorganization contribute? | matched static model |
| remove a candidate community | does the structure do something? | size- and variance-matched random sets |
| rewiring nulls ladder | does learned topology matter? | size-matched non-topological perturbation |
| restore a consolidated structure | can the capability be recovered? | — |

Acute interventions and retrained ablations answer different questions; both are reported.

## 15. Governance and integrity

**Resource ledger.** Per sequence and training step: proxy FLOPs with wall time beside them, active edges, register use, peak memory, structural changes (including reverted ones). Budgets are runtime-enforced.

**Proxy FLOPs.** One real multiply or add = 1 FLOP; a complex multiply-accumulate = 8. Forward cost per input step for GX at Stage 1:

| Term | FLOPs |
|---|---|
| context register, gate, frame | 20N |
| write | 6N |
| query register (G0) | gate 4N + mix 6N = 10N; G1 adds 8N, G2 adds 6N |
| each substep (×K) | rotation 6N + radial 7N + coupling 8E + drive and step 8N |
| readout (query step) | 2FO, with F = 8N real features (default) and O outputs |

Stage 1 is dense ($E=N^2$), so coupling is about 95% of forward cost, and cross-model proxy-FLOP comparisons at Stage 1 are mostly comparisons of recurrent-matrix size. Training proxy FLOPs are estimated as forward × the measured backward/forward wall-time ratio, and never mixed with counted forward FLOPs or with wall time.

**Admission rule** for any new component, variant or structure: coverage does not fall on the preregistered suite; it beats the strongest matched alternative by the preregistered margin on paired-bootstrap CIs at ≥ 10 seeds; its cost increase is reported in ledger units.

**Non-interference.** Evaluation data never train anything; acceptance results are invisible to learning and structure updates; structure updates use validation only.

**Sealed-test budget.** Each gated stage has one preregistration covering all its hypotheses, and exactly one sealed-test evaluation on fresh model seeds and a fresh data seed. Stage 1b.0 is a separate preregistration with no sealed test (replication, calibration, variance). A code change after a sealed evaluation requires a new preregistration, new model seeds and a new data seed.

**Integrity properties:**
- operator semantics do not depend on learned preferences;
- budgets and protections are runtime-enforced;
- unstable runs count as failures;
- every number traces to a row; code and test-file hashes are recorded;
- gates are computed by an analysis function unit-tested on fixtures, including one that must fail each gate;
- deviations from a preregistration are listed with the data they were tested on;
- **every stage reports its results failed-gates-first in a §21 slot**, with the consequence for each downstream claim. A failed gate is never omitted, renamed or re-thresholded.

**Protocol.** Splits: train, validation (all selection), sealed test. A preregistration contains thresholds, arms, seeds, gate functions by name and a code hash. The runner writes one JSON row per (task, model, seed, LR, size) and resumes by key. Each run declares a memory ceiling. Claims attribute their effect to the primitive, the operators, the readout, the prior and the training budget.

## 16. Roadmap (evidence-gated)

| Stage | Content | Gate to proceed |
|---|---|---|
| 0 | smoke test | done |
| 1a | rev13.1 confirmation | done: binding shown; not canonical (C3 failed) |
| **1b.0** | separate preregistration, no sealed test. Replicate at the rev15 primitive with the query register (G1 and G2 arms): recall120, binding4, transform20, compose (both orders), role, kk, at 10 fresh seeds; the core6 joint checkpoint; $\rho_{\min}$ calibration; per-seed variance for 1b seed counts; the §9.1 ladder at dev budget to pick each rung's LR grid | E5, E8, E10, E14, E16–E23, E25 replicate within 0.05 or are relabeled. 1b proceeds either way |
| 1b | H1, H3, H3e, H7, H-CTRL at ≥ 10 seeds; the §5.7 design; one preregistration, one sealed evaluation | H1, H3, H7 gate the stage; H3e decides substrate vs operator; §5.7 decides E7 |
| 1c | H2a, H2b (frequency tasks) | reported either way; rotation stays dynamical only if H2b passes |
| 1d | H-JOINT, H-INT (joint training, interleaving, held-out combinations). Requires a mechanism for E24 first (development track T-LIMIT, below) | gate to Stage 2 |
| 2 | routing families, edge replacement, H5/H6, order-parameter logs, synchrony calibration | H5, H6 gated separately |
| 3 | functional organization by causal intervention; two-hop with the re-entrant query | causal effect against matched nulls |
| 4 | consolidation; endogenous cognition | §7.4 criteria; causal role for internally generated representations |
| 5 | sequence modeling, multimodal input; H4 gated | matched-compute comparison |
| 6 | emergent-scale program (H8–H10) | preregistered after Stage 3 |

**Fallbacks:**
- **H3e equivalence:** keep the phasor operators as an efficient implementation of multiplicative binding; the substrate claim is answered "no advantage on binding", and the program continues on capacity, joint learning and organization.
- **H3a passes, H3e inconclusive:** treat as equivalence downstream.
- **H3a fails:** binding is [OPEN] again; test content-addressed writes.
- **H-CTRL fails with G0 and passes with G1 or G2:** adopt that gate mode through a new preregistration.
- **A-COUP matches GX:** no fabric-level computation is claimed at Stage 1; Stage 2 must show that coupling structure matters before collective claims are made.
- **H2b fails:** apply the rotation policy (§5.7).
- **H5 fails:** the fixed geometric architecture is a valid result.
- **Capacity trigger:** if binding P = 4 stays below pair-correct 0.8 at 64 units with ≥ 20k steps and an LR sweep, open a candidate with $\mathbb R^4$ units under SO(4) actions.
- **E23 persists at 1b (FHRR / coupling-free / ω = 0 match GX):** the Stage-1 substrate claim is answered "operator, not fabric". The fabric is then justified only by H2a, H2b, H-JOINT or Stage 2.
- **No advantage anywhere:** if H2a, H3e, H7 and H-JOINT all fail against the ladder, the fabric research continues on conventional units.

## 17. Interface contract (consumer-agnostic)

### 17.1 Purpose

A downstream system (an agent framework, an operating-system-style orchestrator, a sequence model) uses the fabric only through this contract. The testbed owes consumers nothing else; consumers may not change fabric semantics.

### 17.2 Contract (`osc/osc/api.py`, CONTRACT_VERSION 15.0)

| Item | Definition |
|---|---|
| `FabricConfig` | dataclass: vocab, out, units, dt, substeps, c_scale, bind, gate_bias, query, gate, q_bias, eps_q, couple, rho_min, extra. Defaults equal §18 (the API default gate is G1) |
| `FabricState` | dataclass of tensors: z (re, im), ρ, frame, q, previous token. No hidden module state |
| `FabricCore.init_state(B)` | the reset state of §4 |
| `FabricCore.step(state, x)` | one §5.1 input step; returns a new state. Equals the batch rollout token by token (unit-tested) |
| `FabricCore.features(state, last)` | the §5.5 default readout features |
| `FabricCore.head` | the task head; consumers may attach their own heads to `features` |
| `save` / `load` | one file with contract version, config and weights; `load` refuses a version mismatch |

### 17.3 Guarantees and non-guarantees

- **Guaranteed:** step semantics; state shape $(B,N)$ per register; determinism given seed and inputs on CPU; the §5.6 divergence check applies to consumer use.
- **Not guaranteed:** any capability outside the preregistered task suite; performance at sizes or lengths outside §8.7; stability under consumer-modified parameters.
- **Versioning:** any change to §5.1, §5.4 or §5.5 semantics bumps the major contract version. Consumers pin a version.

## 18. Default hyperparameters (Stage 1)

| | Value |
|---|---|
| parameter target | 7,256; every model within 15% |
| GX units at target | 34 complex units (G1, default); 35 (G0, G2) |
| Δt, K | 0.1, 2 |
| coupling init | 0.2/√N |
| query gate mode | G1 state (§5.4) |
| context gate bias $b_a$ | +4 |
| query gate bias $b_c$ | −1 |
| $\epsilon_q$, $\rho_{\min}$, $\epsilon_u$ | 0.1, 0.1, 0.1 [PLACEHOLDER] |
| optimizer | Adam, LR grid {1, 3, 10}·10⁻³, clip 1.0, batch 64 |
| steps | 1,000 single-task; 3,000 joint (core6); ≥ 20,000 for capacity grids at gate time |
| checkpointing | every 100 steps, best validation |
| eval set | 1,000 sequences; data seeds: train 1000+s, validation 5000+s, evaluation 9000+s, swap twins 9500+s |
| seeds | dev 100–102; ≥ 10 for gates; ≥ 20 for §5.7 |
| top-k; slow step S; r; $S_{\text{rev}}$ | 8; 200; 1; 400 [PLACEHOLDER] |

## 19. Reference implementation map

| Component | File | State |
|---|---|---|
| rev15 fabric: query register, gate modes G0–G2, coupling ablation, frozen fabric, sum dynamics, instrumentation | `osc/osc/fabric15.py` | built, unit-tested |
| real-valued bilinear recurrence (C-RBIL) | `osc/osc/fabric15.py` (`RealBil15`) | built |
| bind-GRU (C-BGRU), tiny transformer (C-TF), registry and matching | `osc/osc/baselines15.py` | built |
| rev15 task suite (§8) | `osc/osc/tasks15.py` (reuses `tasks14.py`) | built, unit-tested |
| trainer and evaluator: per-arm LR grid, held-out evaluation, joint training, explicit sizes, gate instrumentation | `osc/experiments/run15.py` | built |
| development sweep and summary | `osc/experiments/sweep15_dev.sh`, `summarize15.py` | run: 399 rows (§21.3) |
| interface contract | `osc/osc/api.py` | built, unit-tested |
| rev14 frozen code (for reproducing rev14 rows) | `osc/osc/fabric14.py`, `tasks14.py`, `baselines14.py`, `osc/experiments/run14.py` | frozen |
| conventional baselines (IRNN, ORNN, LRU) | `osc/osc/controls.py` | built |
| unit tests | `osc/tests/test_rev14.py`, `test_rev15.py` | passing |
| real-coordinate Jacobian monitor | `osc/osc/fabric14.py` (`jacobian_radius`) | built; port to fabric15 for 1b.0 |
| in-distribution swap, gate clamp, rotation-law tests at fabric15 | — | to build (1b.0) |
| proxy-FLOP counter, seed-reliability, TOST and paired-bootstrap gate functions with fixtures | — | to build (1b.0) |
| frequency tasks | — | to build (1c) |
| routing families, top-k, plasticity, ledger | — | to build (Stage 2) |
| re-entrant query | — | to build (Stage 3) |

## 20. Relation to existing work, exclusions, open risks

### 20.1 Relation to existing architectures

| Family | Shared feature |
|---|---|
| unitary and orthogonal RNNs; LRU, S4, Mamba | near-neutral memory |
| complex-valued and oscillator RNNs (coRNN, LinOSS, AKOrN) | dynamics |
| vector-symbolic architectures, FHRR | binding |
| fast-weight and linear-attention models | associative recall |
| gated and bilinear (multiplicative) RNNs | multiplicative binding without phasor structure (C-BIL, C-RBIL, C-BGRU) |
| mixture of experts, adaptive graph networks | routing |
| reservoir computing | fixed dynamics with a learned readout (A-FROZ) |

No individual mechanism is new. The contribution, if any, is whether integrating geometric binding with learned organization helps, measured against these.

### 20.2 Exclusions (initial implementation)

No spectral readout by default; no symbolic machinery or search inside the fabric; no global eigendecomposition in the forward pass; no autonomous population growth; no consolidation before Stage 4; no consumer-specific mechanisms.

### 20.3 Open risks and known limits

| Risk or limit | Handled in |
|---|---|
| binding may be an operator property, not a substrate property (E19–E21, E26) | H3e on capacity; §9.1 ladder |
| the core tasks do not exercise dynamics, coupling or rotation (E23) | decisive tasks: distractors, chains, length, frequency, joint (§10.3 T-LIMIT) |
| iterated operators, distractor-robust holding, held-out combinations and length extrapolation fail (E24) | [OPEN]; T-LIMIT |
| the Stage-1 fabric may be independent units (no collective computation) | A-COUP; §16 fallback |
| G0 gate is a token classifier | H-CTRL; G1/G2 |
| the context register cannot select earlier contexts by content | [OPEN]; Stage 2 content-addressed gating |
| capacity of one complex number per unit | §8.7; capacity trigger |
| P > 8 needs a larger vocabulary | declared task extension |
| attractor rather than neutral memory | §5.6; 1b.0 |
| learnable-ω stability may be an artifact | §5.7 |
| dev numbers are optimistic (selected on the same seeds) | §12 development discipline |
| top-k threshold crossings destabilize training | §6 logging; §5.6 |
| a stage reports only successes | §15 failure-reporting rule |

## 21. Results and development record

### 21.1 Stage 1a: rev13.1 confirmation (preregistered, 5 fresh seeds)

**Failed:** C3. Removing unbind cost transform20 only 0.241, against 0.30 required.

**Passed:** C1 (≥ 0.995 on every task and seed); C2 (binding4 0.997 vs 0.414 for the best conventional model); C4 (phase scramble costs binding, amplitude scramble does not).

**Verdict:** not canonical. **Consequences:** E10 [OBS]; E14; E7 confounded (→ §5.7); C2 credited to substrate + prior, so H3e is required.

### 21.2 Rev14 → rev15 development (dev seeds 100–102; [DEV])

Setup: 1,000 steps, Adam lr 3e-3, batch 64, clip 1.0, best-validation checkpoint every 100 steps; matched to 7,256 parameters.

**Rev14 baseline.**

| Task | GX14 (register bind) | GX14prev (previous-token bind) |
|---|---|---|
| recall120 | 1.000 ×3 | 1.000 ×3 |
| binding4 pair-correct | 0.993 / 0.989 / 0.996 | 0.996 / 0.988 / 0.993 |
| transform20 | 1.000 ×3 | 1.000 ×3 |
| transform_perm20 | 1.000 / 0.989 / 1.000 | 1.000 ×3 |
| compose key_op | 0.528 / 0.529 / 0.506 | 0.487 / 0.542 / 0.518 |
| compose op_key | 0.613 / 0.652 / 0.604 | 0.297 / 0.296 / 0.318 |

**Query register (compose key_op).**

| Step | 100 | 101 | 102 |
|---|---|---|---|
| + query register, $b_c=+4$ | 0.745 | 0.631 | 0.600 |
| same, 3,000 steps | 0.787 | — | — |
| oracle gate shut on operators (diagnostic) | 1.000 | 1.000 | — |
| $b_c$ = +2 / +1 / 0 | 0.891 / 0.991 / 0.995 | 0.821 / 0.985 / 0.995 | 0.711 / 0.840 / 0.879 |
| **$b_c$ = −1** | **1.000** | **1.000** | **1.000** |
| $b_c$ = −2 | 0.999 | 1.000 | 0.996 |

At $b_c=+4$, the learned gate averaged 0.96 on keys but only 0.52 on operators (range 0.03–1.00): it closed on some operators only.

**Regression check at $b_c=-1$:** recall120 1.000 ×3; binding4 pair-correct 0.994 / 0.995 / 0.988; transform20 and transform_perm20 1.000 ×3; compose op_key 0.998 / 1.000 / 0.999.

**Controls at lr 3e-3 only (binding4 pair-correct; compose key_op):** GRU 0.03–0.04, 0.44–0.47; ChronoGRU 0.03–0.06, 0.41; BigramGRU 0.03–0.04, 0.45–0.46; MulGRU 0.08–0.13, 0.54–0.72; LRU 0.04–0.05, 0.21–0.25; GX14bil 0.966–0.989, 0.51–0.53 (no query register).

### 21.3 Rev15 development sweep (dev seeds 100–102; [DEV])

Rows: `osc/results/dev15_*.jsonl` (399 rows); tables by `osc/experiments/summarize15.py`. Setup as §21.2; controls in the ladder ran the LR grid {1, 3, 10}·10⁻³ with per-arm selection (§12); other tracks ran lr 3·10⁻³. Ranges are min–max over seeds 100–102. Registry names: GX15 = G0, GX15s = G1, GX15r = G2.

**Failed or weak, first (E24):**

| Task | G0 | G1 | G2 | Floor |
|---|---|---|---|---|
| chain4 | 0.212–0.239 | 0.223–0.253 | 0.226–0.254 | 0.125 |
| chain8 | 0.117–0.151 | 0.125–0.136 | 0.180–0.211 | 0.125 |
| distract16 | 0.499–0.538 | 0.501–0.558 | 0.514–0.556 | 0.125 |
| distract64 | 0.132–0.360 | 0.118–0.131 | 0.129–0.297 | 0.125 |
| pipeline40 | 0.306–0.356 | 0.315–0.382 | — | 0.125 |
| tp_heldout (in distribution: 1.000) | 0.226–0.292 | 0.228–0.302 | — | 0.125 |
| chain 1–2 → 4 | 0.153–0.156 | 0.131–0.147 | — | 0.125 |
| recall 120 → 240 | 0.114–0.740 | 0.000–0.756 | — | 0.125 |

Gate instrumentation on these tasks: on distract16 the operator-step query drift is 0.57–0.83 and the gate on value tokens 0.17–0.27, so distractors overwrite the held key. On chains, the register holds (drift 0.03–0.20), but no mechanism applies more than one operator: the readout can undo only the last token.

**Context control (E22):**

| Task | G0 token | G1 state | G2 relational |
|---|---|---|---|
| compose key_op | 0.995–1.000 | 0.998–1.000 | 0.998–1.000 |
| kk | 0.973–0.989 | 0.623–0.979 | 0.966–0.983 |
| **role** | **0.637–0.767** | **0.997–0.998** | **0.991–0.999** |

On compose, the G0 gate is 0.93 on keys and 0.06 on operators, with drift 0.003: the learned policy is "write on keys, hold on operators". On role, G0's key gate collapses to 0.09 (it cannot be both), while G1's query-token gate is 0.99.

**Mechanism-isolation ladder (E23, E26):** binding4 pair-correct; compose key_op accuracy; role accuracy; each arm at its own best LR.

| Model | binding4 pc | compose | role |
|---|---|---|---|
| GX (G0) | 0.988–0.998 | 0.995–1.000 | 0.637–0.966 |
| C-BIL bilinear write | 0.983–0.994 | 0.811–0.998 | 0.511–0.889 |
| C-RBIL real bilinear | 0.987–0.993 | 0.973–0.985 | 0.765–0.936 |
| C-FHRR no dynamics | 0.989–1.000 | 0.997–1.000 | 0.986–0.991 |
| C-BGRU GRU + operators | 0.954–0.977 | 0.776–0.814 | 0.378–0.415 |
| A-COUP no coupling | 0.993–0.998 | 0.999–1.000 | 0.815–0.851 |
| A-FROZ frozen fabric | 0.933–0.957 | 1.000 | 0.684–0.748 |
| A-OMEGA ω = 0 | 0.997–1.000 | 0.999–1.000 | 0.580–0.887 |
| A-NQ no query register | 0.995–0.998 | 0.509–0.522 | 0.539–0.581 |
| MulGRU | 0.567–0.776 | 0.807–0.934 | 0.324–0.349 |
| GRU | 0.027–0.042 | 0.496–0.514 | 0.333–0.365 |
| C-TF one-layer transformer | 0.006–0.025 | 0.484–0.501 | 0.319–0.339 |

The ladder ran role and compose with the G0 gate on every rung; G1 rungs are owed in 1b.0. The one-layer transformer cannot form an induction circuit at this size and budget; a two-layer version is owed before it counts as a fair control.

**Joint training, one checkpoint on core6, 3,000 steps (E25):**

| Model | mean | recall120 | bg4 pc | transform20 | transform_perm20 | compose key_op | compose op_key |
|---|---|---|---|---|---|---|---|
| GX G1 | 0.954–0.980 | 1.000 | 0.812–0.884 | 1.000 | 0.780–0.993 | 0.997–0.998 | 0.996 |
| GX G0 | 0.877–0.886 | 1.000 | 0.766–0.786 | 1.000 | 0.745–0.783 | 0.639–0.711 | 0.971–0.975 |
| C-BIL | 0.825–0.846 | 1.000 | 0.578–0.724 | 1.000 | 0.603–0.744 | 0.514–0.585 | 0.956–0.980 |
| C-TF | 0.699–0.710 | 1.000 | 0.017–0.026 | 1.000 | 0.972–0.984 | 0.486–0.528 | 0.484–0.501 |

Joint training costs binding (pair-correct falls from ≥ 0.99 to 0.81–0.88) at this budget; H-JOINT's non-inferiority margin is not met in development.

**Capacity (E26), pair-correct, seed 100, lr 3·10⁻³, 1,000 steps:**

| P | GX N=8/16/32/64 | C-BIL N=8/16/32/64 | C-RBIL N=8/16/32/64 |
|---|---|---|---|
| 2 | 0.988 / 1.000 / 0.996 / 1.000 | 0.997 / 0.999 / 1.000 / 0.999 | 0.985 / 1.000 / 1.000 / 1.000 |
| 4 | 0.870 / 0.984 / 0.995 / 0.998 | 0.879 / 0.960 / 0.996 / 1.000 | 0.865 / 0.974 / 0.993 / 0.998 |
| 6 | 0.753 / 0.901 / 0.980 / 0.991 | 0.625 / 0.817 / 0.974 / 0.996 | 0.712 / 0.925 / 0.993 / 0.996 |
| 8 | 0.568 / 0.769 / 0.911 / 0.976 | 0.514 / 0.648 / 0.869 / 0.958 | 0.577 / 0.822 / 0.983 / 0.980 |

$P^*(16, 0.05)$: GX 4, C-BIL 4, C-RBIL 4. One seed and a 1,000-step budget: descriptive only.

**Consequences for rev15 (applied above):** default gate G1 (§5.4, §18); E22–E26 added; T-LIMIT development track (§10.3); 1b.0 carries G1 and G2 arms, kk and the joint checkpoint (§16); E23 fallback added. No gate changes threshold.

### 21.4 Stage 1b.0 (pending)

### 21.5 Stage 1b (pending)

**Template for every result slot:**
1. failed gates first, each with observed value and threshold;
2. passed gates;
3. verdict;
4. consequences: E-row relabels and the downstream claims they affect;
5. deviations from the preregistration, with the data they were tested on;
6. report path, code hash, test-file hash.

## 22. Consolidated formulation (summary; §5 is normative)

$$\rho_t=(1-a_t)\rho_{t-1}+a_te^{\mathrm i\phi[x_{t-1}]},\qquad w_t=B[x_t]\odot f_t,\qquad q_t=(1-c_t)q_{t-1}+c_te^{\mathrm i\phi[x_t]}$$
$$z\leftarrow e^{\mathrm i\omega\Delta t}z,\qquad z\leftarrow z+\Delta t\big[(\mu-\beta\lvert z\rvert^2)z+\widetilde C_tz+w_t\big]\qquad(\times K)$$
$$y_T=W_o\big[z_T,\ z_T\odot e^{-\mathrm i\phi[x_T]},\ z_T\odot\overline{\tilde q_T},\ z_T\odot\overline{\tilde q_T}\odot e^{-\mathrm i\phi[x_T]}\big]^{\mathbb R}+b_o$$
$$\Theta\leftarrow\Theta-\eta\nabla\mathcal L,\qquad A\leftarrow\mathcal P(A,\mathcal H)\ \text{every }S\text{ steps (Stage 2+)}$$

| Safeguard omitted above | Normative in |
|---|---|
| frame fallback below $\rho_{\min}$ | §5.3 |
| smooth query normalization $\epsilon_q$ | §5.5 |
| top-k mask | §6 |
| divergence and Jacobian monitoring | §5.6 |
| reset state | §4 |

All of this is subject to compute, memory and structure budgets, enforced by the runtime and charged to the ledger. The fabric supplies laws of interaction; whether organization worth calling computation develops from them is the experimental question.

## Appendix A. Glossary

| Term | Meaning |
|---|---|
| bind / unbind | elementwise multiply by a phasor code / by its conjugate |
| frame | unit-modulus direction of the context register, with fallback |
| query register | gated moving average of phasor codes selecting the query |
| pair-correct | both swap twins answered correctly |
| key-blind | a model that ignores which key was queried |
| rung | one model in the mechanism-isolation ladder (§9.1) |
| dev seed | seeds 100–102, used for development only |
| sealed test | the single preregistered evaluation of a gated stage |
