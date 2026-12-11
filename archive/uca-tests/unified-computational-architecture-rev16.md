# Unified Computational Architecture, revision 16: group-action recurrent fabric

Status: **current specification. Complete, consolidated and standalone.** Date: 2026-12-10.

Everything needed to build, run and judge the architecture is in this document: one normative architecture (§4), the evidence behind every design choice (§3), the tests and gates (§6–§9), the roadmap (§11), the interface (§12) and the full development record (§16). Earlier revisions (12–15) and their reviews are history, archived under `docs/archive/`. Nothing here depends on them.

**This is a testbed, not a product component.** It asks whether a recurrent substrate of small geometric units, acted on by learned group operations and organizing its own connectivity, gives computation that is better, cheaper or more reusable than matched alternatives. No design choice may be justified by one consumer's needs; downstream systems use it only through §12.

**Labels.** Evidence: **[LIT]** literature; **[OBS]** preregistered runs; **[DEV]** development runs on dev seeds 100–102, optimistic by construction and never evidence for a gate; **[OPEN]** untested. Spec: **[CORE]** Stage-1 architecture; **[STAGED]** enabled only when its stage gate passes; **[PLACEHOLDER]** an untuned number that must be calibrated before it gates anything.

**Reader map.** Reviewer: §1.2, §3, §8, §16. Implementer: §4, §5, §12–§14. Program and later stages: §2, §4.8–§4.10, §11.

---

## 1. Purpose, thesis and what is already known

### 1.1 Purpose and thesis

**Purpose.** A trainable recurrent medium in which representations are stored as the states of many small geometric units, **act on one another through learned group operations**, and whose organization (which units interact, and how strongly) is learned on a slower timescale under explicit resource limits.

**Central hypothesis.** Jointly learning geometric dynamics, operations on representations and their organization gives more reusable and adaptable computation than learning parameters inside a fixed architecture.

**The progression the program tests:** store → associate → manipulate → organize → self-regulate. Rev16's evidence covers the first two, part of the third, and none of the last two.

**Non-claims** (none is claimed without evidence meeting §9): consciousness, understanding or emergent intelligence; novelty of any single mechanism (§15); superiority over existing architectures. A stable or beautiful dynamical pattern certifies nothing, and synchrony is not assumed to compute (Schneider et al. 2021) [LIT].

### 1.2 What the development data already show

Development (dev seeds only; §16 has every number) has settled part of the Stage-1 question. The architecture in §4 is the substrate on which the remaining questions are asked, not a claim that the substrate is the answer.

- **Binding and single-hop composition come from the operator, not the substrate.** A multiplicative write plus a matching unbind carries them. Bilinear, real-valued, dynamics-free and coupling-free models match the full fabric, and capacity curves show no phasor advantage (E20, E21, E23, E26).
- **Context control needs a gate that sees state** (E22). The token gate fails same-token-different-role; the state gate solves it.
- **Manipulation works when operations act on held representations during the sequence.** Letting each token rotate the held query solves chains of four operators (E27). The credit is mostly the rotation as an operation: a real model rotating coordinate pairs comes close, real scaling does not.
- **The fabric's own ingredients are not exercised by the core tasks** (E23): dynamics, coupling and rotation can be removed without loss there.
- **Open failures:** chains of eight, distractor-robust holding, held-out operator combinations and length extrapolation (E24, E27). Giving operators a non-commuting group (SO(4)) does not fix held-out combinations (E29): the right algebra is necessary, not sufficient.
- **One checkpoint holds six capabilities** (mean 0.95–0.98), with binding losing 0.11–0.18 to interference (E25).

**Therefore rev16 changes three things.** The primitive is stated as a **group action** on small real blocks, with the U(1) phasor as its cheapest case (§4.2), because what works is the algebra of exact, invertible, norm-preserving operations, not complex numbers as such. **Operations act on held representations** through one register law (§4.4), with the operator action on by default. And the decisive questions move to where the fabric can still earn credit: manipulation, interference, organization (§8, §10).

**The core comparison is the mechanism-isolation ladder** (§7): every claim is tested against the model that removes exactly one ingredient. Conventional RNNs are a floor, not the comparison.

## 2. Research program

### 2.1 Levels and the emergence boundary

| Level | What it is | Status |
|---|---|---|
| local | each unit's state on its group orbit (direction) and its modulus | supported for memory and binding (E5, E6, E10) |
| relational | relations between units and between inputs and held context | carried by bind/unbind, the gates and the operator action |
| collective | higher-order organization of many units: modes, communities, routing | the program's target; untested |

**Circular causality.** Relations change coupling (routing, §4.8), coupling shapes future activity, activity drives learning of relations and structure (plasticity, §4.9). Whether this loop produces organization worth calling computation is the experimental question.

**Emergence boundary.**
- **Provided:** the unit state space and its group, interaction laws (dynamics, bind, unbind, action), the register law, plasticity rules, resource limits, input and output interfaces, the objective.
- **Learned:** every code, every gate, every action, coupling, routing and readout.
- **Must eventually emerge:** what to bind, when to retrieve, what representations mean, higher-order organization, decision strategies.
- **Out of scope:** prescribing the organization of intelligence: no self-model module, reasoning hierarchy, memory taxonomy or monologue controller.

**Supplied versus developed operations.** The long-run aim is that operations (binding, selection, logic, decisions) become functional properties of interacting units rather than supplied components. The evidence runs against doing this early: without a supplied binding operator, nine architectures plateau at the key-blind ceiling (E9), and every rev16 capability traces to a supplied operation (E23, E27). A phase-alignment readout such as $\mathrm{Re}(z_A\bar z_B)$ computing XOR is the supplied relational operator, not an emergent one. Any operator-free arm is judged on what ordinary networks cannot show: distributed, causally necessary (§9.4), reused across contexts and reorganizing after lesions. Solving a Boolean function is not evidence, because any trained network does.

### 2.2 Later hypotheses (stated now, preregistered only after Stage 3)

- **H8 cross-scale integration:** collective variables predict and causally constrain unit activity better than unit-level descriptions (autonomy test, §9.2).
- **H9 recursive representation:** internally generated representations re-enter the fabric and drive later computation, beyond the re-entrant query (§4.10).
- **H10 functional self-model:** the fabric represents its own state in a way that is causally used to control computation.
- **H11 developed registers:** a register-free fabric (for example the ECS context-by-regime arm, §2.4) with learned organization develops functional equivalents of the context and query registers, shown by intervention (clamping the candidate subpopulation reproduces a register clamp) and by matching the register model on role and compose. Route: **register distillation** (train with registers, anneal their use, test under removal). Registers stay until this is shown.

No rev16 result is evidence for H8–H11.

### 2.3 Long-horizon track: a minimal closed-loop organism (Stage 4+)

The organism question is whether the fabric becomes more competent through its own organization: persistent experience, structural plasticity, recovery from damage, continual learning, internal regulation. Its test is a small closed-loop agent in a simple environment (remember locations, learn associations, predict changes, act, adapt when the environment changes), with scheduled lesions and new tasks after old ones, compared against fixed recurrent networks, neural cellular automata, fast-weight memories and small transformers under matched budgets.

**Distributed, unified memory, as measurements.** Memory as a property of the medium means no unit holds a whole item, units are shared across items, and the collective state decides what is accessible. Each claim has a test or stays a description: partial-cue reconstruction; overlap interference (shared vs disjoint units); lesion robustness against size-matched nulls; selectivity (how few units an item activates); context restoration after interruption; continual integration without loss. An implicit context field $c_t=\Phi(z_t,G_t)$ is tested by H8 and H11, not assumed.

**Decisions** are tested as evidence accumulation: noisy, conflicting cues, then a choice, with the trajectory checked for attractor-like commitment (§5) against a matched GRU.

**Biologically inspired mechanisms** (dynamic synapses, modulatory fields, homeostasis, local plasticity, endogenous activity) enter one at a time, each named against one measured failure (for example homeostasis against length extrapolation, E24) and tested against the fixed fabric and a matched conventional alternative. None is added because it is more brain-like. The unit need not stay two-dimensional (§4.2).

### 2.4 Operator-free substrate track (ECS, Stage 2+ development)

The strongest version of the program removes every supplied operation: a homogeneous medium in which logic, memory, context and decisions exist only as transient dynamical configurations (attractors, phase-locked assemblies, metastable trajectories). It is specified here so that it is tested on the same terms as the reference, not substituted for it.

**Equation.** $\dot z_i=(\alpha_i(t)+\mathrm i\omega_i-\lvert z_i\rvert^2)z_i+\sum_jW_{ij}(t)\,g(z_j)+I_i(t)+\eta_i(t)$, integrated by the §4.6 split scheme, with complex $W$ (strength and preferred phase offset), a saturating $g$, input $I$ through a learned encoder and noise η. No registers, no bind or unbind, no operator action.

**Candidate mechanisms, each a declared arm:**
- **context as regime modulation:** $\alpha_i^{\text{eff}}=\alpha_i+\mathrm{Re}\sum_kW^{\text{ctx}}_{ik}z_k$: background activity shifts which units are excitable. This is the operator-free counterpart of R1/R2 and the first concrete H11 candidate;
- **homeostatic budget:** $\sum_j\lvert W_{ij}\rvert\le C_{\max}$ per row, forcing reuse of motifs;
- **multi-timescale plasticity:** fast state, medium excitability and synaptic gain, slow error- or reward-modulated phase-coherence learning of $W$, alongside gradient training (never replacing it until it matches it on a task);
- **decisions by symmetry breaking** between mutually inhibitory assemblies under accumulating evidence (§2.3);
- **regulation:** a slow, low-dimensional population reads order parameters (coherence $R(t)$, energy, unresolved competition) and sets gain and noise (Stage 4).

**How it is judged.** On the rev16 tasks, not on Boolean truth tables (any trained network learns those): binding4, role, compose and chain4 against GX and a matched real-valued leaky-integrator RNN. E9 predicts it fails binding without an operator; that prediction is its first test. Beyond accuracy it must pass five diagnostics: (1) causal necessity of assemblies (lesioning intermediate units or scrambling their phases degrades the mapping while direct paths remain); (2) reuse of the same units across contexts; (3) recovery after removing 10–20% of active units without retraining; (4) composition of separately learned primitives on unseen sequences; (5) every result side by side with the matched non-oscillatory RNN. A pass on accuracy without the diagnostics is function approximation, not emergence.

## 3. Evidence ledger (canonical)

**Init caveat.** E5–E10 and E14 were obtained at coupling init 0.5/√N with forward Euler; under the rev16 integrator and init they are conditional until Stage 1b.0 replicates them (§11).

| ID | Finding | Label | Source |
|---|---|---|---|
| E1 | Near-unit-modulus recurrent memory solves long delayed recall; gated RNNs at default init struggle at short budgets | [LIT] | Le et al. 2015; Arjovsky et al. 2016; Orvieto et al. 2023; Tallec & Ollivier 2018 |
| E2 | Recurrent associative capacity must grow with the number of stored pairs | [LIT] | Arora et al. 2023; Schlag et al. 2021 |
| E3 | Binding-by-synchrony is contested in neuroscience; ML synchrony models support phase as a grouping code | [LIT] | Shadlen & Movshon 1999; Reichert & Serre 2014; Löwe et al. 2022; Miyato et al. 2025 |
| E4 | Phasor (FHRR) binding: elementwise complex multiplication binds, the conjugate unbinds, superposition holds several pairs with interference | [LIT] | Plate 1995; Kanerva 2009; Frady et al. 2018; Kleyko et al. 2022 |
| E5 | Complex-state models and the LRU tie at ceiling on recall at delays 60 and 120; the GRU fails at 400 | [OBS] | Rev13 report |
| E6 | Stored information is in direction, not magnitude; unit-modulus states work | [OBS] | Rev13 report |
| E7 | ω = 0 trained unstably at delay 120 while learnable ω was stable; **confounded** by Euler and init growth | [OBS], confounded | Rev13, 13.1 reports; resolved by §5.1 |
| E8 | A linear readout of additively driven state cannot transform ((s + o) mod 8); multiplicative interactions can | [OBS] | Rev13 report |
| E9 | Without a binding operator, 9 architectures plateau at the key-blind ceiling on binding | [OBS] | Rev13 report |
| E10 | Bind-write + unbind-readout binds: binding4 0.997 on 5 fresh seeds vs 0.41 for 9 other models; removing either operator returns to the ceiling; phase scramble costs 0.45, amplitude scramble nothing | [OBS] | Rev13.1 confirmation |
| E11 | Rotation helps on frequency-carrying tasks | [OPEN] | §6.7 |
| E12 | Adaptive topology, functional organization, higher-order structure help | [OPEN] | Stages 2–3 |
| E13 | Coupling init 0.5/√N gives initial one-step Jacobian radius ≈ 1.10; 0.2/√N gives 1.017–1.045 (N = 16–64, 10 draws) | [OBS] (analysis) | §4.11 |
| E14 | Unbind makes transformation reliable but not necessary (transform20 5/5 with unbind, 3/5 without) | [OBS] | Rev13.1 report |
| E15 | The rotation laws at readout time are algebraic identities | [LIT] (algebra) | §9.3 |
| E16 | With unbind by the last token only, single-hop composition (key then operator) sits at 0.51–0.53 | [DEV] | §16.2 |
| E17 | A query register with saturated gate bias +4 reaches 0.60–0.79; with the gate forced shut on operators (oracle) 1.000: the gate was the bottleneck | [DEV] | §16.2 |
| E18 | Query-gate bias sweep +2/+1/0/−1/−2: composition 0.81/0.94/0.96/**1.000 ×3**/0.998 | [DEV] | §16.2 |
| E19 | GRU, chrono-GRU, bigram GRU and LRU do not bind (pair-correct 0.03–0.06) | [DEV] | §16.2 |
| E20 | A bilinear-write fabric binds as well as the phasor fabric (0.97–0.99 vs 0.98–1.00) | [DEV] | §16.2 |
| E21 | A GRU given the same multiplicative write and query operators binds (≈ 0.98 at its best LR), and so does a real bilinear recurrence | [DEV] | §16.3 |
| E22 | Role conflict: token gate 0.64–0.77, state gate 0.997–0.998, relational gate 0.991–0.999. kk: 0.97–0.99, 0.62–0.98 (one weak seed), 0.97–0.98 | [DEV] | §16.3 |
| E23 | Dynamics-free (0.989–1.000 pc; compose 0.997–1.000; role 0.986–0.991), coupling-free and ω = 0 fabrics match the full fabric on binding and composition; a frozen random fabric loses a little binding (0.93–0.96) | [DEV] | §16.3 |
| E24 | Chains of 4 and 8 operators (0.12–0.25), 16 and 64 distractors (0.50–0.56; 0.12–0.36), the 40-step pipeline (0.31–0.38), held-out operator pairs (0.23–0.30 vs 1.000 in distribution), chain 1–2 → 4 (0.13–0.16) and recall 120 → 240 (0.00–0.76) fail. Distractors overwrite the query (drift 0.57–0.83) | [DEV] | §16.3 |
| E25 | Joint core6 checkpoint (3,000 steps): state gate mean 0.954–0.980, binding pc 0.81–0.88; token gate 0.877–0.886; bilinear 0.825–0.846; one-layer transformer 0.699–0.710 | [DEV] | §16.3 |
| E26 | Capacity curves (1 seed): no phasor advantage. Capacity score $\bar A$: phasor 0.854, real bilinear 0.858, complex bilinear 0.805 | [DEV] | §16.3 |
| E27 | Operator action on the query: chain4 at 3,000 steps 0.994–0.999 (no action 0.379–0.522). With per-arm LR grids: real rotation of coordinate pairs 0.831–0.972, real scaling 0.541–0.619. No core-task regression. chain8 0.13–0.52; distract16 0.51–0.57; tp_heldout 0.28–0.34; preservation bias −3 lifts distract64 to 0.48–0.50 but not distract16 | [DEV] | §16.4 |
| E28 | The context gate's +4 start is its prior: starts of 0 break compose (0.49–0.50) and kk (0.34); +1 is no better than +4 | [DEV] | §16.4 |
| E29 | **A non-commuting action alone does not give held-out composition.** SO(4) block action on the query (closed quaternion form, N = 28): tp_heldout at 3,000 steps 0.286–0.346 vs U(1) action 0.277–0.336; chain4 at 1,000 steps 0.474–0.709 vs U(1) 0.763–0.771. No core regression (binding4 pc 0.990–0.995, compose 0.999–1.000, role 0.978–0.995, transform_perm20 1.000) | [DEV] | §16.4 |

**Reading.** What works is a small algebra: exact invertible bind/unbind, gates that see state, and norm-preserving actions on held representations. A real model given the same algebra does most of the same work, so the substrate claim must be earned elsewhere: on interference, organization and the open failures. The fabric's distinctive dynamics are not yet used by any task that succeeds.

## 4. Architecture [CORE unless marked]

### 4.1 State and notation

$$\mathcal F_t=(z_t,\;\rho_t,\;f_t,\;q_t;\;G_t,\;\Theta,\;M_t)$$

| Symbol | Meaning | Shape | Stage |
|---|---|---|---|
| $z_t$ | fabric state, $N$ units | $\mathbb C^N\cong\mathbb R^{2N}$ | CORE |
| $\rho_t$, $f_t$ | context register and its unit frame | $\mathbb C^N$ | CORE |
| $q_t$ | query register | $\mathbb C^N$ | CORE |
| $G_t=(A,g_t)$ | permitted mask and active coupling gates | $\{0,1\}^{N\times N}$, $[0,1]^{N\times N}$ | STAGED (dense until Stage 2) |
| $\Theta$ | learned parameters | | CORE |
| $M_t$ | registry of consolidated structures | set | STAGED (Stage 4) |
| $x_t$ | input token, vocabulary $\mathcal V$, $t=0..T$ | integer | |

$\odot$ elementwise product; $\bar z$ conjugate; $\lvert\cdot\rvert$ elementwise modulus; $v^{\mathbb R}=[\mathrm{Re}\,v,\mathrm{Im}\,v]$. A pair of complex units $(z_{2k},z_{2k+1})$ is identified with the block $(\mathrm{Re}\,z_{2k},\mathrm{Im}\,z_{2k},\mathrm{Re}\,z_{2k+1},\mathrm{Im}\,z_{2k+1})\in\mathbb R^4$, read as a quaternion. Units have no predetermined semantic role.

**Reset at sequence boundaries.** $z_0^-=0$, $\rho_0=\mathbf 1$, $f_0=\mathbf 1$, $q_{-1}=0$.

### 4.2 The unit: a small block acted on by a group

Each unit is a point in a small real space acted on by a compact group. Rev16 uses two cases.

| Group | Block | Parameters per action | Commutes? | Closed form |
|---|---|---|---|---|
| **U(1)** (default) | one complex unit, $\mathbb R^2$ | 1 angle ψ | yes | $v\mapsto v\,e^{\mathrm i\psi}$ |
| **SO(4)** | a pair of complex units, $\mathbb R^4$ | 6: $(a,b)\in\mathbb R^3\times\mathbb R^3$ | no | $v\mapsto \exp(a)\,v\,\exp(b)$ (quaternion products) |

**Why these.** Every element is exactly invertible ($g^{-1}=g^\top$), preserves norm, and composes in closed form, so binding, unbinding and repeated action never accumulate scale error. U(1) is the cheapest case and is all that commuting operator families (cyclic shifts) need. SO(4) is the cheapest block with non-commuting actions that keeps the U(1) bind/unbind codes intact: the unit circle of each complex unit sits inside the block. Having the right group is necessary for non-commuting composition but, in development, not sufficient (E29): SO(4) is therefore a declared development variant, not a 1b arm.

**The SO(4) closed form (solved).** Every rotation of $\mathbb R^4$ is $v\mapsto p\,v\,\bar r$ for unit quaternions $p,r$ (the isoclinic decomposition). With pure quaternions $a,b$, $\exp(a)=(\cos\lvert a\rvert,\ \sin\lvert a\rvert\,a/\lvert a\rvert)$, and $\mathrm{expm}(L_a+R_b)\,v=\exp(a)\,v\,\exp(b)$, where $L_a$, $R_b$ are the skew left- and right-multiplication matrices; they commute, so the exponential factors. This replaces a 4 × 4 matrix exponential with two quaternion exponentials and two Hamilton products, is the identity at $(a,b)=0$, and is unit-tested against `matrix_exp`. Measured: one training step (batch 64, N = 28, one CPU thread) takes 0.09 s with the quaternion form against 0.21 s with `matrix_exp`, and 0.074 s for the U(1) action at N = 32.

**Binding stays U(1) in both cases.** E20, E21 and E26 show the choice of binding primitive does not change binding; U(1) is the cheapest exact one. The group choice affects only the operator action (§4.5) and, as a declared variant, the fabric rotation.

### 4.3 One input step (canonical)

For input $x_t$, $(z_{t-1},\rho_{t-1},f_{t-1},q_{t-1})\mapsto(z_t,\rho_t,f_t,q_t)$:

1. **Context register** (register law §4.4, instance R1) and its frame $f_t$; **write** $w_t=B[x_t]\odot f_t$ ($w_0=B[x_0]$).
2. **Query register** (§4.4, instance R2), including the operator action (§4.5).
3. **Coupling** $\widetilde C_t=\mathrm{Mask}_{\text{top-}k}(A\odot g_t\odot C)$; at Stage 1, $\widetilde C_t=C$ (§4.8).
4. **$K$ substeps of the split integrator** from $z\leftarrow z_{t-1}$ (§4.6). The result is $z_t$.
5. After the last input, $K_{\text{think}}$ optional input-free steps with $w=0$ and both registers held.

The readout (§4.7) is applied at the query step only.

### 4.4 The register law (one law, two instances)

$$r_t=(1-\gamma_t)\,\mathcal A_t(r_{t-1})+\gamma_t\,e^{\mathrm i\phi[s_t]},\qquad \gamma_t=\sigma(u^\top h_t+b)\in(0,1)$$

| Instance | Source $s_t$ | Action $\mathcal A_t$ | Gate input $h_t$ | Init $b$ | Role |
|---|---|---|---|---|---|
| **R1 context** $\rho$ | $x_{t-1}$ ($t\ge1$) | identity | $[B[x_{t-1}]^{\mathbb R},B[x_t]^{\mathbb R}]$ | +4 ($\gamma\approx0.98$) | **track** the previous token |
| **R2 query** $q$ | $x_t$ | operator action of $x_t$ (§4.5) | mode G1: $[B[x_t]^{\mathbb R},q_{t-1}^{\mathbb R},z_{t-1}^{\mathbb R}]$ | −1 ($\gamma\approx0.27$) | **hold** the query |

**Properties (exact).** (i) Residual form: $r_t=\mathcal A_t(r_{t-1})+\gamma_t(e^{\mathrm i\phi[s_t]}-\mathcal A_t(r_{t-1}))$; a shut gate preserves $\mathcal A_t(r_{t-1})$ exactly. (ii) Because every $e^{\mathrm i\phi}$ and every action is norm-preserving, $\lvert r_{t,i}\rvert\le1$ for all $t$. (iii) Mixing unit phasors can cancel: $\gamma=0.5$ between opposite phases gives $\lvert r_i\rvert=0$.

**Frame (R1).** $f_{t,i}=\rho_{t,i}/\lvert\rho_{t,i}\rvert$ if $\lvert\rho_{t,i}\rvert\ge\rho_{\min}$, else $f_{t,i}=f_{t-1,i}$ (no gradient through the fallback). So $\lvert f\rvert\equiv1$ and the bind is exactly invertible. $\rho_{\min}=0.1$ [PLACEHOLDER], calibrated in 1b.0 over {0.01, 0.05, 0.1, 0.2}: the smallest value whose binding4 pair-correct is within 0.01 of the best. The fallback rate is logged and tested as a predictor of error.

**Initialization rule.** A register that must **hold** starts preservation-biased and unsaturated, $\lvert b\rvert\le2$ and $\sigma(b)\le0.5$; a saturated start ($b=+4$, $\sigma'\approx0.018$) prevented learning (E17). A register that must **track** starts at its prior; lower starts hurt (E28).

**Gate modes for R2** (matched parameters within 15%; $u$ starts at 0, so every mode starts at $\sigma(b)$):

| Mode | $h_t$ | Status |
|---|---|---|
| G0 token | $B[x_t]^{\mathbb R}$ | ablation: the same token always gets the same gate (fails role conflict, E22) |
| **G1 state** | $[B[x_t]^{\mathbb R},q_{t-1}^{\mathbb R},z_{t-1}^{\mathbb R}]$ | **default** |
| G2 relational | $[(B[x_t]\odot\bar q_{t-1})^{\mathbb R},z_{t-1}^{\mathbb R}]$ | declared alternative; 1b.0 selects G1 or G2 (§8.1) |

The gate reads the unrotated $q_{t-1}$. **Limit:** R1 can hold a context but cannot select among earlier contexts by content (§15.3).

### 4.5 Operator action on the query [CORE, default U(1)]

$$\mathcal A_t(q)=\begin{cases}q\odot e^{\mathrm i\psi[x_t]} & \text{U(1), default}\\ \text{per block }k:\ v_k\mapsto\exp(a_k[x_t])\,v_k\,\exp(b_k[x_t]) & \text{SO(4) variant}\end{cases}$$

ψ (or $a,b$) is learned and zero at init, so the action starts as the identity and the model starts identical to the action-free one.

**Composition (solved).** With the gate shut over steps $t_1..t_k$: U(1) gives $q=q_0\odot e^{\mathrm i\sum_j\psi[x_{t_j}]}$, so any sequence of the same operators in any order gives the same result; SO(4) gives the ordered product $q=\big(\prod_{j=k}^{1}g_{t_j}\big)q_0$, which distinguishes $o_1o_2$ from $o_2o_1$. U(1) therefore represents cyclic and other commuting operator families exactly; non-commuting families (transform_perm) need SO(4) or richer.

**Read-out consequence.** The Hq readout $z\odot\overline{\tilde q}$ unbinds with the *transformed* query: an operator applied to the query is applied to what is retrieved. This is how the stored value is manipulated during the sequence rather than reconstructed at readout.

**Matched controls** (§7): action off; real diagonal scaling $q\odot(1+\psi[x_t])$; exact rotation of real coordinate pairs $(q_i,q_{i+N})$ in the real bilinear model. The pair-rotation control isolates rotation from complex-valued binding.

### 4.6 Fabric dynamics: split integrator

Each substep, from $z$:
1. **exact rotation** $z\leftarrow e^{\mathrm i\omega\Delta t}\odot z$;
2. **radial, coupling and drive** $z\leftarrow z+\Delta t\big[(\mu-\beta\odot\lvert z\rvert^2)\odot z+\widetilde C_tz+w_t\big]$;
3. **projection** (variant N only) $z\leftarrow z/\max(\lvert z\rvert,\epsilon)$.

**Why exact rotation.** Forward Euler on the rotation multiplies $\lvert z\rvert$ by $\sqrt{1+\omega^2\Delta t^2}$ per substep, confounding rotation with growth (E7) [LIT: IMEX splitting as in coRNN, LinOSS].

**Radial term (solved).** Without coupling and drive, $\frac{d}{dt}\lvert z\rvert^2=2(\mu-\beta\lvert z\rvert^2)\lvert z\rvert^2$: for $\mu\le0$ the modulus decays and the phase is untouched; for $\mu>0$ it settles at $\lvert z\rvert^2=\mu/\beta$. At the init $\mu=0$ the radial direction contracts slowly (rate $\beta\lvert z\rvert^2$) while the phase direction is exactly neutral. This is why the multi-step Jacobian at init has $\sigma_{\max}\approx1.1$ and $\sigma_{\min}\approx10^{-3}$ over 10 steps (§5): the medium keeps direction and forgets magnitude, which is what E6 says the information needs.

**Symmetry.** The substep commutes with a global U(1) phase $z\mapsto e^{\mathrm i\alpha}z$ when $w$ is rotated by the same α. This equivariance makes the readout rotation laws identities (§9.3). On a block, the global phase is left multiplication by the unit quaternion $e^{\alpha\mathbf i}$. The SO(4) action $v\mapsto\exp(a)\,v\,\exp(b)$ therefore keeps the symmetry through its right factor always, and through its left factor only when $a$ is parallel to $\mathbf i$; the U(1) action keeps it exactly. Breaking it on the query path is intended: non-commuting operators must distinguish orientations.

**Declared variant.** Fabric rotation by an SO(4) generator per block (ω generalized to a skew 4 × 4 generator) is specified but not built; it is opened only if H2b passes for U(1) rotation.

### 4.7 Readout

$$\tilde q_T=\frac{q_T}{\sqrt{\lvert q_T\rvert^2+\epsilon_q^2}},\qquad \mathrm{feat}_T=\big[z_T,\ z_T\odot e^{-\mathrm i\phi[x_T]},\ z_T\odot\overline{\tilde q_T},\ z_T\odot\overline{\tilde q_T}\odot e^{-\mathrm i\phi[x_T]}\big]^{\mathbb R}\in\mathbb R^{8N},\qquad y_T=W_o\,\mathrm{feat}_T+b_o.$$

The four blocks are activation, unbind by the last token (Hk), unbind by the query (Hq) and both. $\epsilon_q=0.1$ [PLACEHOLDER] makes an uncertain (small) query unbind weakly rather than wrongly. All unbind codes are unit-modulus or smoothly normalized; for orthogonal codes $\bar c=c^{-1}$, so conjugate and inverse coincide. The relational readout $Q_{ij}=z_i\bar z_j$ is diagnostic only (invariant to common rotation by construction).

### 4.8 Coupling, routing and topology [routing and topology STAGED, Stage 2]

| Mechanism | What changes | Timescale | Stage |
|---|---|---|---|
| parameter learning | strengths $C$ | medium | CORE |
| dynamic routing | gates $g_t$ | fast | 2 |
| structural plasticity | mask $A$ | slow | 2 |

Routing is not structural learning; structural learning is a persistent change to $A$. **Gate families**, at matched parameters: static $g=1$; state-conditioned $g_{ij}=\sigma(f_\eta(z_i,z_j))$; relational $g_{ij}=\sigma(f_\eta(Q_{ij}))$. **Top-k** ($k=8$ [PLACEHOLDER]): keep the $k$ largest scores per row (ties by lower index); gradients through kept gates; a straight-through variant is declared, never mixed; log turnover and mask flips. **Coupling ablation:** $C\equiv0$ is a required control (§7); if it matches, no fabric-level computation is claimed.

### 4.9 Learning, plasticity and consolidation

**Objective.** $\mathcal L=\mathcal L_{\text{task}}$ (cross-entropy) in learnability experiments; later $\mathcal L+\lambda_c\hat C_{\text{compute}}+\lambda_m\hat C_{\text{memory}}+\lambda_s\hat C_{\text{structure}}$, with hard limits runtime-enforced. Adam, per-arm LR grid {1, 3, 10}·10⁻³, clip 1.0, batch 64, no weight decay on $\mu,\beta,\omega,C$.

| Timescale | Update | Schedule |
|---|---|---|
| fast | §4.3 | every input step |
| medium | $\Theta\leftarrow\Theta-\eta\nabla\mathcal L$ | every batch |
| slow | $A\leftarrow\mathcal P(A,\mathcal H)$ | every $S$ steps, Stage 2+ |

**Structural plasticity [Stage 2].** Trace over a candidate pool (active edges plus $k$ random inactive candidates per row, resampled each slow step): $e_{ij}\leftarrow\mathrm{clip}(\rho_e e_{ij}+\overline{\mathrm{Re}(z_i\bar z_j)},\pm e_{\max})$, $\rho_e=0.99$, $e_{\max}=10$ [PLACEHOLDER]; correlation is never usefulness. Utility $U_{ij}$ is the validation-loss increase when masked (gradient × weight, with periodic exact checks). Per row per slow step: remove up to $r=1$ lowest-utility active edges outside their grace period and add the same number of highest-$\lvert e\rvert$ candidates (fixed budget). A new edge starts at $C_{ij}=0$ and is **forced into the active set for its $S_{\text{rev}}$-step grace period** regardless of its top-k score (charged as one extra edge), so it receives gradient. Every change, including reversals, is logged and charged. Guard: §5.

**Collective diagnostics (analysis only).** Structural modes (Laplacian of $\lvert C\rvert+\lvert C\rvert^\top$; connection Laplacian of $(C+C^\dagger)/2$); dynamical modes (local Jacobian, DMD); candidate collective variables $\Phi_k(z_t)$ for the autonomy test; participation ratio against an untrained baseline; synchrony $r(t)$; phase-locking; state energy. "Harmonic" is reserved for demonstrated integer frequency ratios.

**Consolidation [Stage 4].** A structure $\mathcal C=(V_c,E_c,\Theta_c,\mathcal I_c)$ is a candidate when it shows reproducible contribution across seeds, causal importance against size- and variance-matched nulls, reuse across contexts, generalization, and value $V(\mathcal C)=\mathbb E[\sum_h\gamma^h\Delta U_h]-C_{\text{maint}}>0$. Consolidation freezes and protects it, reversibly, with scheduled re-qualification.

### 4.10 Re-entrant query [STAGED, Stage 3]

The first mechanism where an internally *decoded* representation drives the next computation (two-hop retrieval). At the query step, $p=\mathrm{softmax}(W_k\,\mathrm{feat}_T)$ over keys, $u=\sum_kp_k e^{\mathrm i\phi[k]}$, $\hat f=u/\sqrt{\lvert u\rvert^2+\epsilon_u^2}$ ($\epsilon_u=0.1$ [PLACEHOLDER]). **Internal step $T\to T{+}1$:** one input-free §4.6 step with $w=0$, R1 held and R2 replaced by $\hat f$; then $\hat v'=z_{T+1}\odot\overline{\hat f}$ feeds a second readout. Gradients flow through $z_{T+1}$, $\hat f$ and the softmax. A convex combination of angles is not used (it fails at the wrap); a straight-through hard variant is declared, never mixed. Control: the same model given the intermediate key explicitly.

### 4.11 Parameters, initialization and derived properties

| Parameter | Parameterization | Init | Note |
|---|---|---|---|
| $\mu\in\mathbb R^N$ | free | 0 | neutral modulus (§4.6) |
| $\beta\in\mathbb R^N_{>0}$ | softplus | β = 1 | saturation |
| $\omega\in\mathbb R^N$ | free, or frozen 0 | U(0.5, 3) | §5.1 |
| $C\in\mathbb C^{N\times N}$ | real, imaginary parts | each N(0, σ²/N), σ = 0.2 | neutrality below |
| $B$ | real, imaginary parts | N(0, 1) | input codes |
| $\phi$ | angles | U(0, 2π) | binding and query codes |
| $u_a,b_a$ / $u_c,b_c$ | register gates | 0, +4 / 0, −1 | §4.4 |
| ψ (U(1)) or $(a,b)$ (SO(4)) | action | 0 | identity at init |
| $\epsilon_q$, $\rho_{\min}$ | | 0.1, 0.1 | [PLACEHOLDER] |
| $\Delta t$, $K$ | fixed | 0.1, 2 | declared in every report |

**Neutrality at init (solved, then measured).** At $z=0$ and $\mu=0$ the radial term vanishes and the real-coordinate Jacobian of one input step is $J=\prod_{K}R_\omega(I+\Delta t\,C)$, with $R_\omega$ orthogonal. By the circular law, $C$ with complex entries of total variance $2\sigma^2/N$ has spectral radius $\approx\sigma\sqrt2=0.283$, so $\varrho(J)\lesssim(1+\Delta t\,\sigma\sqrt2)^K=1.057$. Measured: 1.017–1.045 (N = 16–64, 10 draws), inside the neutral window [0.95, 1.05]. The rotation interleaving keeps the measured value below the bound. Rerun the check whenever $N$, $K$, $\Delta t$, σ or $k$ change.

### 4.12 Cost and size

**Proxy FLOPs** (one real multiply or add = 1; complex multiply-accumulate = 8; one transcendental = 1; gathers 0). Forward cost per input step (`analysis15.proxy_flops_step`, unit-tested):

| Term | FLOPs |
|---|---|
| R1 context register, frame, write | 29N + 1 |
| R2 query register, G1 | 20N + 1 (G0 −8N; G2 −2N) |
| U(1) action | 8N (SO(4): ≈ 40N, two quaternion exponentials and two Hamilton products per block) |
| rotation factors | 2N |
| each substep (×K) | 21N + 8E (rotation 6N, radial 7N, coupling 8E, drive and step 8N) |
| readout (query step) | 15N + 2·8N·O |

Stage 1 is dense ($E=N^2$): coupling is ≈ 84% of per-step cost at N = 32 (U(1) action) and ≈ 95% by N = 128, so Stage-1 FLOP comparisons are mostly comparisons of recurrent-matrix size. Training FLOPs are forward × the measured backward/forward wall-time ratio on CPU, reported separately.

**Parameters at the target (7,256, every model within 15%).** Default (G1, U(1) action), N = 32: codes $B,\phi$ 2,112; coupling 2,048; μ, β, ω 96; gates 322; action ψ 704; head 2,056; total **7,338**. SO(4) variant, N = 28: 7,430 (action 1,848). G1 without action, N = 34: 7,184.

## 5. Stability and monitoring (canonical)

**Jacobians.** $J$ is the one-input-step Jacobian of $z$ in real coordinates (the dynamics are not holomorphic). $J^{\text{full}}$ is the Jacobian of the full recurrent state $[z,\rho,q]^{\mathbb R}$ (frame switch held); its register blocks are zero at init. The **multi-step** Jacobian $J_{t:t+h}=\partial z_{t+h}/\partial z_t$ along a real trajectory is reported by $\sigma_{\max},\sigma_{\min}$; a spectral radius near 1 is not sufficient for memory when dynamics are non-normal or time-varying.

| Check | Rule | When | Action |
|---|---|---|---|
| neutral init | $\varrho(J)\in[0.95,1.05]$ at $z=0$ and on 10 short random trajectories | before training | fails the run, except arms declared high-growth by design (§5.1 Euler and 0.5/√N cells), which log it |
| multi-step memory | $\sigma_{\max},\sigma_{\min}$ of $J_{t:t+h}$, $h\in\{10,100\}$, blank-period and task trajectories | before and after training | reported |
| divergence | NaN or $\max\lvert z_i\rvert>10^3$ | every sequence | run counted as failure, rows kept |
| drift | $\varrho(J)$, $\varrho(J^{\text{full}})$ every 100 steps | training | logged |
| memory type | spectrum and fixed points on blank periods; z-modulus and phase drift at delays 120 / 240 / 480 | after training | reported |
| mask-flip spikes | $\varrho(J)$ on flip steps, 1% sample | Stage 2 | logged |
| plasticity guard | revert a structural change if $\varrho(J)\notin[0.9,1.1]$ or validation loss worsens > 2% within $S_{\text{rev}}$ | Stage 2 | revert |
| synchrony | $r(t)$ over active units ($\lvert z\rvert>10^{-4}$), baseline $1/\sqrt{N'}$; warning $r>0.5$, collapse $r>0.9$ [PLACEHOLDER] | evaluation | log only until calibrated |

### 5.1 ω-stability design (Stage 1b)

Recall120 as a 2 × 2 × 2 factorial: integrator {Euler, exact} × coupling init {0.5/√N, 0.2/√N} × ω {learnable, 0}. In each (integrator, init) cell, $D$ is the mean paired difference in per-seed accuracy (learnable − 0) with a paired-bootstrap CI; "≈ 0" is TOST within ±0.10, "> 0" means the CI excludes 0; ≥ 20 seeds per arm, final count from 1b.0 variance for 80% power.

| Exact + 0.2 | Exact + 0.5 | Euler + 0.2 | Conclusion |
|---|---|---|---|
| ≈ 0 | > 0 | — | E7 was init growth |
| ≈ 0 | ≈ 0 | > 0 | E7 was Euler growth |
| ≈ 0 | ≈ 0 | ≈ 0 | E7 does not replicate |
| > 0 | any | any | learnable ω aids optimization (a training claim) |
| otherwise | | | inconclusive: keep ω learnable, claim nothing |

**Rotation policy.** No dynamical role for fabric rotation is claimed until H2b is decided; if H2b fails and §5.1 shows ω is unneeded, ω = 0 and rotation survives only in bind, unbind and action.

## 6. Tasks (canonical)

Vocabulary of 22 tokens: values 0–7, keys 8–15, BLANK 16, QUERY 17, operators 18–21. Targets are values. Data seeds are separate from model seeds. Code: `osc/osc/tasks15.py` (imports the rev14 generators from `tasks14.py` unchanged; all generators unit-tested).

### 6.1 Core

| Task | Definition | Floor |
|---|---|---|
| recall(D) | symbol, D blanks, QUERY → symbol; D = 120 | 1/8 |
| binding(P) | P (key, value) pairs, distinct keys and values, QUERY, key → value; P ∈ {1..8}; swap twins | accuracy 1/P; pair-correct §9.1 |
| transform(D) | s, D blanks, QUERY, o → (s + o) mod 8 | 1/8 |
| transform_perm(D) | s, D blanks, QUERY, o₁, o₂ → $\pi_{o_2}(\pi_{o_1}(s))$; 4 fixed pairwise non-commuting permutations | 1/8 |
| compose (key_op / op_key) | 2 pairs, QUERY, key and operator in either order → (value + o) mod 8 | 1/8 |

### 6.2 Manipulation, control and interleaving

| Task | Definition | Tests |
|---|---|---|
| chain(k) | 2 pairs, QUERY, key, $o_1..o_k$ → (value + Σo) mod 8; k ∈ {1, 2, 4, 8, 16} | repeated action on a retrieved value |
| distract(D) | 2 pairs, QUERY, key, D distractors (BLANK or value, p = 0.5), operator; D ∈ {4, 16, 64} | holding through irrelevant content |
| kk | 3 pairs, QUERY, key_a, key_b, operator → value(key_b) + o | updating on a second key |
| role | [flag], 3 pairs, QUERY, key_a, key_b; flag OP0 → value(key_a), OP0+1 → value(key_b) | same token, different role |
| pipeline(D) | 3 pairs, D blanks, QUERY, key, operator; D = 40 | bind, hold, retrieve, transform in one sequence |

### 6.3 Generalization (train and evaluation distributions differ)

| Task | Train | Evaluate |
|---|---|---|
| tp_heldout | transform_perm without pairs H = {(0,1), (1,2), (2,3), (3,0)} | only pairs in H |
| chain 1–2 → 4, → 8 | k ∈ {1, 2} | k = 4, 8 |
| recall 120 → 240; recall mix → 240 | delay 120; delays U[60, 180] | delay 240 |

Validation data always come from the **training** distribution.

### 6.4 Joint training

One checkpoint, round robin of tasks (one task per batch). **core6** = {recall120, binding4, transform20, transform_perm20, compose key_op, compose op_key}; **manip8** = core6 + {chain4, role}. Selection on mean validation accuracy; single-task models are the reference.

### 6.5 Capacity and limit sweeps

| Dimension | Grid |
|---|---|
| pairs × units | P ∈ {2, 4, 6, 8} × N ∈ {8, 16, 32, 64} |
| recall delay | 120, 240, 480, 960, 1,920 |
| chain length | 1, 2, 4, 8, 16 |
| distractors | 0, 4, 16, 64, 256 |
| budget | 100, 300, 1,000, 3,000 steps |
| unit granularity | reals per unit ∈ {1, 2, 4, 8} at fixed total state reals, matched separately on parameters and on FLOPs |

**Capacity score** $\bar A$ = mean pair-correct over P ∈ {2, 4, 6, 8} × N ∈ {8, 16} (`analysis15.capacity_score`). $P^*(N,\epsilon)=\max\{P:\text{pair-correct}\ge1-\epsilon\}$ and $S^*(P)$ (minimum state reals for pair-correct ≥ 0.8) are reported, never gated. P > 8 needs a larger vocabulary (a declared extension).

### 6.6 Analytic reference

For FHRR superposition of P pairs in N random-phase units, the unbound value carries signal 1 and crosstalk of variance ≈ (P − 1)/N per unit, so the readout SNR grows as N/(P − 1) [LIT, Plate 1995]. Capacity curves are reported against this reference.

### 6.7 Later tasks

Frequency tasks for H2b (sinusoid discrimination, interval timing, continuous delay and reconstruction; Stage 1c preregistration). Two-hop (§4.10) and latent rehearsal ($K_{\text{think}}\in\{0,4,16\}$, same steps for every baseline) at Stage 3. Organism environment and evidence accumulation at Stage 4 (§2.3).

## 7. Controls and matching (canonical)

### 7.1 Mechanism-isolation ladder

Every rung keeps the same query register, gate mode, readout family and action setting where the ingredient allows; the context operator and the query operator are matched independently.

| Code | Model | Question |
|---|---|---|
| GX | reference (§4) | — |
| C-BIL | complex bilinear write $W[x_{t-1}]\odot B[x_t]$ instead of the phasor bind | is phasor binding needed? |
| C-RBIL | real bilinear recurrence, state $\mathbb R^{2N}$, unbind $h\odot U[x_T]$, real query register | is complex geometry needed? |
| C-RBIL-rot / -scale | C-RBIL with the pair-rotation or scaling action | is the phasor action needed, or only rotation? |
| C-BGRU | GRU core given the same real bilinear write and query operators | is the oscillator primitive needed? |
| C-FHRR | phasor bind and unbind, no dynamics ($z\leftarrow z+w$) | is recurrent dynamics needed? |
| C-FW | fast-weight associative memory (outer-product write, query read) [to build] | is a recurrent fabric better than a fast-weight memory? |
| A-COUP | $C\equiv0$ | is collective interaction used? |
| A-FROZ | frozen random $C,\omega,\mu,\beta$ | must the fabric learn? |
| A-OMEGA | ω = 0 | does fabric rotation contribute? |
| A-NQ | no query register | is the query register needed? |
| A-ACT | action off | is the operator action needed? |
| C-TF | causal transformer, sinusoidal positions; **two layers** required to count (one layer cannot form an induction circuit) [two-layer to build] | how competitive is the system? |

**Eligibility for "best" comparator:** only isolation rungs (C-BIL, C-RBIL and its action variants, C-BGRU, C-FHRR, C-FW). A-rungs answer "is this ingredient used?"; C-TF answers competitiveness.

**Where each rung runs.** Full ladder on the gate slice: binding4, compose (both orders), role, kk, chain4. Slim core for broad sweeps: GX, C-FHRR, C-RBIL-rot, A-COUP, A-ACT, C-TF.

**Conventional floor:** GRU (default and chrono), IRNN, ORNN, LRU, bigram GRU, multiplicative GRU. **Other ablations:** no bind, no unbind, previous-token register ($\gamma\equiv1$), unit modulus (variant N), gate modes G0/G2.

### 7.2 Matching

Parameters within 15% of 7,256; state reals reported for every model plus a state-matched arm in gated comparisons; the same step budget, LR grid, clipping and checkpoint rule for every model (§9.2).

## 8. Hypotheses and gates

**Thresholds.** In gated runs (≥ 10 seeds), "≥ x" means mean ≥ x **and** seed reliability ≥ 0.9 at x (`analysis15.passes_threshold`). Descriptive runs (5–9 seeds) never pass; development runs (3 dev seeds) are exempt from seed minimums because they are never evidence.

### 8.1 Stage 1b

| | Test | Gate |
|---|---|---|
| H1 learnability | recall120, transform20, binding P ∈ {1..4}, compose (both orders) | ≥ 0.99 on recall and transform; binding accuracy ≥ 0.99 at P = 1, pair-correct ≥ 0.90 at P ∈ {2, 3, 4}; ≥ 0.95 per compose order |
| H3 relational binding | binding(P): (a) pair-correct ≥ 0.8 at P = 4; (b) $S^*(4)\le$ best conventional; (c) in-distribution swap ≥ 0.8 vs an unqueried-key control; (d) phase-scramble pair-correct upper 95% bound ≤ $(1/P)^2+0.02$, amplitude-scramble cost upper bound ≤ 0.05 | all four |
| H3e substrate vs operator | GX vs best eligible rung on $\bar A$ | decision tree, δ = 0.05 |
| H-ACT manipulation | chain4: GX vs A-ACT, and GX vs best of C-RBIL-rot / C-RBIL-scale | chain4 ≥ 0.95; decision tree vs each comparator, δ = 0.05 |
| H7 composition | tp_heldout; chain 1–2 → 4 | ≥ 0.95 |
| H-CTRL context control | role and kk with the mode selected in 1b.0 | ≥ 0.95 on both |

**Decision tree** (`analysis15.h3e_verdict`, one fixture per branch): (1) **advantage** if the 95% CI lower bound of mean(GX − comparator) > 0 and the mean ≥ δ; (2) else **equivalence** if the 90% CI lies inside (−δ, +δ); (3) else **inconclusive**: nothing is credited, the program continues as under equivalence, and no equivalence is claimed.

**Expected outcomes, stated before the data.** On $\bar A$, development predicts equivalence or inconclusive against C-RBIL (0.854 vs 0.858). On H-ACT, development predicts advantage over A-ACT and scaling, and inconclusive against pair rotation (0.994–0.999 vs 0.831–0.972 at three seeds). H7 is expected to fail on tp_heldout: neither the U(1) nor the SO(4) action helps it (E24, E29).

**Gate-mode and action selection** (before the 1b preregistration is hashed): 1b.0 runs G1 and G2; the higher mean validation accuracy over role and kk becomes the 1b mode. The action group for 1b is U(1); SO(4) stays in development until it beats U(1) on a held-out task (E29).

**Multiplicity.** The stage verdict is the conjunction of H1, H3 and H7. Per-hypothesis CI claims (H3d, H3e, H-ACT, H-CTRL) are Holm-adjusted across the six 1b hypotheses at familywise α = 0.05.

### 8.2 Later gates

| | Test | Gate | Stage |
|---|---|---|---|
| H2a geometric memory | vs chrono-GRU, IRNN, ORNN, LRU on distractors, 2× extrapolation, multi-item capacity | CI of the paired difference > 0 | 1c |
| H2b rotation | exact-rotation ω sweep vs ω = 0 on frequency tasks | as H2a | 1c |
| H-JOINT | core6 and manip8 checkpoints vs single-task models; GX vs best rung | ≥ 0.95 per task; one-sided non-inferiority to single-task within 0.03 | 1d |
| H-INT | pipeline and held-out combinations | ≥ 0.95 | 1d |
| H5 structural utility | factorial simple effect of adaptivity on the geometric substrate, $J_{G1}-J_{G0}$ | CI excludes 0 and ≥ m₅ | 2 |
| H6 joint utility | interaction $(J_{G1}-J_{G0})-(J_{C1}-J_{C0})$ | CI excludes 0 and ≥ max(m₆, 0.25·max main effect) | 2 |

H5/H6: {conventional, geometric} × {fixed, adaptive}, ≥ 10 seeds per cell; $J$ is higher-is-better: held-out accuracy, or (if cost is the named primary) $1-F/F_{\text{ref}}$ at matched accuracy; m₅ = m₆ = 0.05 [PLACEHOLDER]. **H4 economy** (gains per proxy FLOP and per state real) is reported throughout and gated at Stage 5.

### 8.3 Development tracks (never gated)

- **T-LIMIT:** chain8 (diagnose with an oracle action, ψ fixed to the exact cyclic shift, to separate learning the action from reading it out; curriculum over chain lengths); distractors (G2 with a content-match signal, distractors in training, gate logged separately on distractor and target tokens; stronger preservation bias); held-out combinations (the right group is not enough, E29: next, train on chains of non-commuting operators so actions must compose, constrain actions to be shared between single-operator and pair tasks, and test whether the readout memorizes pairs by probing the query after each operator); length (memory type and drift first, then mixed delays).
- **T-ORG (Track B):** routing and edge replacement tried on joint-training interference (E25) before 1d. Stage-2 gates are unchanged.
- **T-CAP, T-JOINT, T-GATE, T-LADDER:** capacity and granularity curves; joint and interleaved training; gate instrumentation; the full ladder on every task.

## 9. Metrics, statistics, instrumentation, interventions

### 9.1 Metrics and floors

Accuracy; pair-correct; seed reliability (Wilson interval); time-to-threshold; learning-curve AUC; held-out lengths and combinations; $\bar A$, $P^*$, $S^*$; parameters, state reals, proxy FLOPs, active edges, wall time, peak memory; dynamics diagnostics; gate instrumentation (§9.5); organization metrics (Stage 2+), each shown causally.

**Pair-correct.** On a swap-twin pair (identical inputs except two pairs' values exchanged) the score is 1 only if both twins are correct. Generator invariants (unit-tested): P ≥ 2; swapped values distinct; the queried key is one of the swapped keys; exactly two value tokens differ. Floors: deterministic key-blind 0; uniform guess among shown values $(1/P)^2$; uniform over 8 values 1/64.

### 9.2 Statistics and selection

≥ 5 seeds descriptive, ≥ 10 gates, ≥ 20 for §5.1; 95% paired-bootstrap CIs of differences. **Selection:** every arm runs the same LR grid and selects its own LR and its best-validation checkpoint (every 100 steps); pairs are by seed; validation is from the training distribution. **Mechanism gates** declare their type: *necessary* (ablation fails on every seed) or *reliability* (seed reliability falls by a stated amount on Wilson intervals). **Floor claims:** upper 95% bound ≤ floor + preregistered margin. **Equivalence:** TOST, 90% CI inside ±margin. **Non-inferiority:** one-sided lower 95% bound > −margin. **Decodability is not use;** every representational claim needs an intervention. **Autonomy test** for collective variables: predict $\Phi_{t+1}$ from $(\Phi_t,u_t)$ against persistence, input-only, random-projection, PCA, DMD and full-state baselines, same predictor class, held-out skill at several horizons. **Development discipline:** dev seeds 100–102 only; anything chosen on them is [DEV]; design changes are recorded in §16 with their data. All tests are in `osc/osc/analysis15.py` with fixtures that include failing cases.

**Reporting.** Every report declares integrator, rotation arm, init scale, gate mode, action group, clipping, LR grid and selected LRs, and puts the floor beside every number.

### 9.3 Rotation laws (implementation checks)

At readout time: (1) state rotated by θ gives overlap $\kappa\to e^{\mathrm i\theta}\kappa$; (2) state and query code rotated together leave the unbound value unchanged; (3) key and value codes rotated by α before binding give $\kappa\to e^{2\mathrm i\alpha}\kappa$ (Hk; for Hq with $\tilde q_T$ in place of $e^{\mathrm i\phi[x_T]}$). Laws 1–2 are unit tests; mid-sequence versions are empirical. Overlap: $\kappa=\langle c(v),\hat v\rangle/(\lVert\hat v\rVert\lVert c(v)\rVert)$.

### 9.4 Interventions

| Intervention | Question | Control |
|---|---|---|
| per-unit random phase | is direction used? | amplitude ×U[0.5, 1.5] |
| in-distribution swap | is stored content used? (H3c) | same code into an unqueried key's frame |
| gate clamp | is the query register used? | clamp on non-query tokens |
| action clamp (ψ → 0 at test) | is the operator action used? | clamp on non-operator tokens |
| state reset mid-sequence | does continuity matter? | — |
| ω = 0, $C=0$ retrained | do rotation and coupling contribute? | exact rotation in both arms |
| freeze routing / plasticity | does reorganization contribute? | matched static model |
| remove a candidate community | does the structure do something? | size- and variance-matched random sets |
| rewiring nulls | does learned topology matter? | size-matched non-topological perturbation |
| lesion units or edges | is the function distributed? | size-matched random lesions |

Acute interventions and retrained ablations answer different questions; both are reported.

### 9.5 Instrumentation

| Signal | Definition |
|---|---|
| gate by category | mean $\gamma$ over value, key, blank, query, operator, distractor tokens |
| gate slope | mean $\gamma(1-\gamma)$; saturated if < 0.05 |
| gate-gradient norm | $\lVert\nabla(u,b)\rVert$ at steps 1, 10, 100, final |
| residual query drift | $1-\mathrm{Re}\langle q_t,\mathcal A_t q_{t-1}\rangle/(\lVert q_t\rVert\lVert q_{t-1}\rVert+\epsilon)$ on operator steps (intended action is not corruption); ≤ 0.01 where the query must be held |
| query modulus | $\lvert q_T\rvert$ |
| learned vs oracle gap | accuracy with learned gate minus gate forced by task semantics (diagnostic only) |
| frame fallback rate | §4.4 |
| Jacobians | §5 |

## 10. Governance and integrity

**Resource ledger:** per sequence and training step: proxy FLOPs (wall time beside), active edges, register use, peak memory, structural changes including reversals; budgets runtime-enforced.

**Admission rule** for any new component: coverage does not fall on the preregistered suite, and either (a) it beats the strongest matched alternative by the margin on paired-bootstrap CIs at ≥ 10 seeds, or (b) it is non-inferior within the margin and cuts a preregistered resource by ≥ 10%.

**Non-interference:** evaluation data never train anything; structure updates use validation only.

**Sealed tests:** each gated stage has one preregistration and one sealed evaluation on fresh model seeds and a fresh data seed. 1b.0 is a separate preregistration with no sealed test. A code change after a sealed evaluation requires a new preregistration, seeds and data seed.

**Integrity:** operator semantics do not depend on learned preferences; unstable runs count as failures; every number traces to a row; code and test hashes are recorded; gates are computed by fixture-tested functions; deviations are listed with their data; **every stage reports failed gates first** in a §16 slot, with consequences. A failed gate is never omitted, renamed or re-thresholded.

**Protocol:** train / validation (all selection) / sealed test. The runner writes one JSON row per (task, model, seed, LR, size) and resumes by key; each run declares a memory ceiling.

## 11. Roadmap and fallbacks

| Stage | Content | Gate |
|---|---|---|
| 0, 1a | smoke test; rev13.1 confirmation | done (1a not canonical: C3 failed) |
| **1b.0** | separate preregistration, no sealed test, 10 fresh seeds. Single tasks recall120, binding4, transform20, compose, role, kk, chain4 with G1/G2 and the U(1) action (replicates E5, E8, E10, E14, E16–E18, E22, E27, E28); the gate slice ladder and $\bar A$ at N ∈ {8, 16} (E19–E21, E23, E26; fixes the best rung); core6 and manip8 for GX and the best rung (E25); calibration of $\rho_{\min}$, seed counts, neutral-init and multi-step Jacobians | each listed E row replicates within 0.05 (`analysis15.replicates`) or is relabeled; gate mode selected. 1b proceeds either way |
| 1b | H1, H3, H3e, H-ACT, H7, H-CTRL; §5.1; one sealed evaluation | H1, H3, H7 gate the stage; H3e, H-ACT follow the decision tree |
| 1c | H2a, H2b | reported either way |
| 1d | H-JOINT, H-INT, once T-LIMIT has an E24 candidate | gates confirmed Stage-2 claims; T-ORG development may start earlier |
| 2 | routing, edge replacement, H5/H6, synchrony calibration; ECS track in development (§2.4) | H5, H6 separately |
| 3 | functional organization by intervention; two-hop | causal effect against matched nulls |
| 4 | consolidation; organism track (§2.3) | §4.9 criteria; organism targets preregistered after Stage 2 |
| 5 | sequence modeling, multimodal input; H4 gated | matched compute |
| 6 | H8–H11 | preregistered after Stage 3 |

**Fallbacks.**
- H3e equivalence or inconclusive: binding is credited to the operator (or nothing); the program continues on manipulation, joint learning and organization; no equivalence claim from an inconclusive result.
- H3a fails: binding is [OPEN]; test content-addressed writes.
- H-ACT inconclusive against pair rotation: the action is credited to rotation, not to complex numbers.
- H-ACT fails against A-ACT at 10 seeds: the action is dropped; manipulation is [OPEN].
- H-CTRL fails with the selected mode: reported failed; the other mode only through a new preregistration.
- A-COUP matches GX: no fabric-level computation is claimed until Stage 2 shows structure matters.
- H2b fails: rotation policy (§5.1).
- Capacity trigger: if binding4 stays below pair-correct 0.8 at 64 units with ≥ 20k steps and an LR sweep, open SO(4) units for binding.
- No advantage anywhere (H2a, H3e, H-ACT, H7, H-JOINT all fail against the ladder): the program continues on conventional units.

## 12. Interface contract (consumer-agnostic)

`osc/osc/api.py`, **CONTRACT_VERSION 16.0**. A downstream system uses the fabric only through this contract; consumers may not change fabric semantics.

| Item | Definition |
|---|---|
| `FabricConfig` | vocab, out, units, dt, substeps, c_scale, bind, gate_bias, query, gate, q_bias, eps_q, couple, rho_min, act ∈ {none, u1, so4}, extra; defaults equal §13 |
| `FabricState` | tensors: z (re, im), ρ, frame, q, previous token; no hidden module state |
| `FabricCore.init_state(B)` | the §4.1 reset |
| `FabricCore.step(state, x)` | one §4.3 step; equals the batch rollout token by token (unit-tested for every gate mode and action) |
| `FabricCore.features(state, last)` | the §4.7 features |
| `FabricCore.head` | task head; consumers may attach their own to `features` |
| `save` / `load` | one file with contract version, config, weights; `load` refuses a version mismatch |

**Guaranteed:** step semantics; state shape (B, N) per register; CPU determinism given seed and inputs; §5 divergence check in consumer use. **Not guaranteed:** capability outside the preregistered suite; performance outside §6.5; stability under modified parameters. Any change to §4.3–§4.7 semantics bumps the major version.

## 13. Defaults (Stage 1)

| | Value |
|---|---|
| parameter target | 7,256; every model within 15% |
| GX | N = 32, G1, U(1) action (7,338 parameters) |
| Δt, K; coupling σ | 0.1, 2; 0.2 |
| gate biases $b_a$, $b_c$ | +4, −1 |
| $\epsilon_q$, $\rho_{\min}$, $\epsilon_u$ | 0.1 each [PLACEHOLDER] |
| optimizer | Adam, LR grid {1, 3, 10}·10⁻³ per arm, clip 1.0, batch 64 |
| steps | 1,000 single-task core; 3,000 for chains and joint; ≥ 20,000 for capacity grids at gate time |
| checkpointing | every 100 steps, best validation |
| eval and data seeds | 1,000 sequences; train 1000+s, validation 5000+s, evaluation 9000+s, swap twins 9500+s |
| model seeds | dev 100–102; ≥ 10 gates; ≥ 20 for §5.1 |
| Stage 2 | top-k 8; slow step S 200; r 1; $S_{\text{rev}}$ 400 [PLACEHOLDER] |

## 14. Implementation map

Module names keep their rev15 prefix so development rows reproduce; registry names map to rev16 roles below.

| Component | File | State |
|---|---|---|
| fabric: register law, gate modes, U(1) and SO(4) actions (matrix and closed quaternion forms), coupling ablation, frozen fabric, sum dynamics, traces | `osc/osc/fabric15.py` (`Fabric15`, `so4_act_q`) | built, unit-tested |
| C-RBIL with scaling and pair-rotation actions | `fabric15.py` (`RealBil15`) | built |
| C-BGRU, C-TF (one layer), registry, matching | `osc/osc/baselines15.py` | built |
| tasks (§6) | `osc/osc/tasks15.py` | built, unit-tested |
| trainer: per-arm LR grid, held-out evaluation, joint training, sizes, gate instrumentation, residual drift | `osc/experiments/run15.py` | built |
| sweeps and summaries | `osc/experiments/sweep15_*.sh`, `summarize15.py` | run (§16) |
| statistics and gates, capacity score, Jacobians (radius, multi-step), neutral init, FLOPs, generator invariants | `osc/osc/analysis15.py` | built, fixture-tested |
| interface | `osc/osc/api.py` (16.0) | built, unit-tested |
| conventional baselines | `osc/osc/controls.py`, `baselines14.py` | built |
| rev14 frozen code | `fabric14.py`, `tasks14.py`, `baselines14.py`, `run14.py` | frozen |
| full-state Jacobian, C-FW, two-layer C-TF, action clamp | — | to build (1b.0) |
| frequency tasks; routing, top-k, plasticity, ledger; re-entrant query; organism environment | — | Stages 1c, 2, 3, 4 |

**Registry → rev16 role:** GX15sa = GX default (G1, U(1) action); GX15s4 / so4q = SO(4) action; GX15s = A-ACT; GX15 = G0; GX15r = G2; GX15nq = A-NQ; GX15nc = A-COUP; GX15fz = A-FROZ; GX15w0 = A-OMEGA; BIL15 = C-BIL; FHRR15 = C-FHRR; RBIL15 / RBIL15r / RBIL15a = C-RBIL / -rot / -scale; BGRU15 = C-BGRU; TF15 = C-TF.

## 15. Relation to existing work, exclusions and risks

### 15.1 Related families

Unitary and orthogonal RNNs, LRU, S4, Mamba (near-neutral memory); complex-valued and oscillator RNNs, coRNN, LinOSS, AKOrN (dynamics); vector-symbolic architectures and FHRR (binding); fast weights and linear attention (associative recall); multiplicative and bilinear RNNs (binding without phasors); group-equivariant and Lie-group networks (learned group actions); mixture of experts and adaptive graph networks (routing); reservoir computing (fixed dynamics); neural cellular automata (local rules, global organization, damage recovery). The ladder (§7) operationalizes these as controls. No single mechanism is new; the contribution, if any, is whether integrating them with learned organization helps.

### 15.2 Exclusions

No consumer-specific mechanisms; no consolidation before Stage 4.

### 15.3 Open risks

| Risk | Handled in |
|---|---|
| binding and manipulation are operator properties, not substrate properties | H3e, H-ACT, ladder |
| the core tasks do not exercise dynamics, coupling or rotation | decisive tasks (§6.2–§6.3), T-LIMIT, T-ORG |
| chains of 8, distractors, held-out combinations and length fail; a non-commuting group alone does not fix held-out combinations (E29) | T-LIMIT; [OPEN] |
| the Stage-1 fabric may be independent units | A-COUP |
| registers are engineered roles, not developed ones | H11 |
| the context register cannot select earlier contexts by content | Stage 2 content-addressed gating |
| one complex number per unit limits capacity | §6.5; capacity trigger |
| attractor rather than neutral memory | §5 memory type and multi-step Jacobian |
| learnable-ω stability may be an artifact | §5.1 |
| dev numbers are optimistic | §9.2 development discipline |
| top-k crossings destabilize training | §4.8 logging; §5 |
| a stage reports only successes | §10 failure-first rule |

## 16. Results and development record

### 16.1 Stage 1a: rev13.1 confirmation (preregistered, 5 fresh seeds)

**Failed:** C3 (removing unbind cost transform20 only 0.241 against 0.30 required). **Passed:** C1 (≥ 0.995 everywhere), C2 (binding4 0.997 vs 0.414), C4 (phase scramble costs binding, amplitude does not). **Verdict:** not canonical; E7 confounded; C2 credited to substrate + prior, hence H3e.

### 16.2 Rev14 → rev15 development ([DEV])

Setup: 1,000 steps, Adam 3·10⁻³, batch 64, clip 1.0, best-validation checkpoint every 100 steps, 7,256-parameter target. Rows: `osc/results/dev14*.jsonl`.

Rev14 baseline: recall120 and transform20 1.000 ×3; binding4 pc 0.989–0.996; transform_perm20 0.989–1.000; compose key_op 0.506–0.529, op_key 0.604–0.652.

| Query register (compose key_op) | seed 100 | 101 | 102 |
|---|---|---|---|
| $b_c=+4$ | 0.745 | 0.631 | 0.600 |
| oracle gate shut on operators | 1.000 | 1.000 | — |
| $b_c$ = +2 / +1 / 0 | 0.891 / 0.991 / 0.995 | 0.821 / 0.985 / 0.995 | 0.711 / 0.840 / 0.879 |
| **$b_c$ = −1** | **1.000** | **1.000** | **1.000** |
| $b_c$ = −2 | 0.999 | 1.000 | 0.996 |

Conventional controls at 3·10⁻³ (binding4 pc): GRU 0.03–0.04, chrono-GRU 0.03–0.06, bigram GRU 0.03–0.04, multiplicative GRU 0.08–0.13, LRU 0.04–0.05; bilinear fabric 0.966–0.989.

### 16.3 Rev15 development sweep ([DEV])

Rows: `osc/results/dev15_*.jsonl`. Ranges are min–max over seeds 100–102; ladder rungs at their own best LR.

| Gate modes | G0 token | G1 state | G2 relational |
|---|---|---|---|
| compose key_op | 0.995–1.000 | 0.998–1.000 | 0.998–1.000 |
| kk | 0.973–0.989 | 0.623–0.979 | 0.966–0.983 |
| role | 0.637–0.767 | 0.997–0.998 | 0.991–0.999 |

| Ladder (G0 on every rung) | binding4 pc | compose | role |
|---|---|---|---|
| GX | 0.988–0.998 | 0.995–1.000 | 0.637–0.966 |
| C-BIL | 0.983–0.994 | 0.811–0.998 | 0.511–0.889 |
| C-RBIL | 0.987–0.993 | 0.973–0.985 | 0.765–0.936 |
| C-FHRR | 0.989–1.000 | 0.997–1.000 | 0.986–0.991 |
| C-BGRU | 0.954–0.977 | 0.776–0.814 | 0.378–0.415 |
| A-COUP | 0.993–0.998 | 0.999–1.000 | 0.815–0.851 |
| A-FROZ | 0.933–0.957 | 1.000 | 0.684–0.748 |
| A-OMEGA | 0.997–1.000 | 0.999–1.000 | 0.580–0.887 |
| A-NQ | 0.995–0.998 | 0.509–0.522 | 0.539–0.581 |
| multiplicative GRU | 0.567–0.776 | 0.807–0.934 | 0.324–0.349 |
| GRU | 0.027–0.042 | 0.496–0.514 | 0.333–0.365 |
| C-TF (one layer) | 0.006–0.025 | 0.484–0.501 | 0.319–0.339 |

| Failures (E24) | G0 | G1 | G2 | floor |
|---|---|---|---|---|
| chain4 / chain8 | 0.212–0.239 / 0.117–0.151 | 0.223–0.253 / 0.125–0.136 | 0.226–0.254 / 0.180–0.211 | 0.125 |
| distract16 / 64 | 0.499–0.538 / 0.132–0.360 | 0.501–0.558 / 0.118–0.131 | 0.514–0.556 / 0.129–0.297 | 0.125 |
| pipeline40 | 0.306–0.356 | 0.315–0.382 | — | 0.125 |
| tp_heldout (in distribution 1.000) | 0.226–0.292 | 0.228–0.302 | — | 0.125 |
| chain 1–2 → 4 | 0.153–0.156 | 0.131–0.147 | — | 0.125 |
| recall 120 → 240 | 0.114–0.740 | 0.000–0.756 | — | 0.125 |

| Joint core6, 3,000 steps (E25) | mean | binding4 pc | transform_perm20 | compose key_op |
|---|---|---|---|---|
| GX G1 | 0.954–0.980 | 0.812–0.884 | 0.780–0.993 | 0.997–0.998 |
| GX G0 | 0.877–0.886 | 0.766–0.786 | 0.745–0.783 | 0.639–0.711 |
| C-BIL | 0.825–0.846 | 0.578–0.724 | 0.603–0.744 | 0.514–0.585 |
| C-TF | 0.699–0.710 | 0.017–0.026 | 0.972–0.984 | 0.486–0.528 |

(recall120 and transform20 are 1.000 for every model; op_key ≥ 0.96 except C-TF 0.48–0.50.)

| Capacity, pair-correct, seed 100 (E26) | P | N = 8 / 16 / 32 / 64 |
|---|---|---|
| GX | 2 / 4 / 6 / 8 | 0.988/1.000/0.996/1.000 · 0.870/0.984/0.995/0.998 · 0.753/0.901/0.980/0.991 · 0.568/0.769/0.911/0.976 |
| C-BIL | 2 / 4 / 6 / 8 | 0.997/0.999/1.000/0.999 · 0.879/0.960/0.996/1.000 · 0.625/0.817/0.974/0.996 · 0.514/0.648/0.869/0.958 |
| C-RBIL | 2 / 4 / 6 / 8 | 0.985/1.000/1.000/1.000 · 0.865/0.974/0.993/0.998 · 0.712/0.925/0.993/0.996 · 0.577/0.822/0.983/0.980 |

### 16.4 Manipulation and context-gate development ([DEV]; E27–E29)

| Task | G1, no action | G1 + U(1) action | G2 + U(1) action | C-RBIL | C-RBIL + scaling |
|---|---|---|---|---|---|
| chain4 | 0.223–0.253 | 0.763–0.771 | 0.542–0.732 | 0.237–0.251 | 0.233–0.266 |
| chain4, 3,000 steps | 0.379–0.522 | **0.994–0.999** | — | — | 0.530–0.564 |
| chain4, 3,000 steps, LR grid | — | 0.994–0.999 | — | pair rotation 0.831–0.972 | 0.541–0.619 |
| chain8 (3,000 steps) | 0.125–0.136 (1k) | 0.125–0.515 | — | — | 0.294–0.435 |
| chain 1–2 → 4 | 0.131–0.147 | 0.352–0.515 | 0.215–0.390 | 0.133–0.143 | 0.160–0.184 |
| chain16 | — | 0.099–0.121 | 0.102–0.138 | — | — |
| pipeline40 | 0.315–0.382 | 0.304–0.462 | 0.288–0.381 | — | — |
| tp_heldout | 0.228–0.302 | 0.277–0.336 | 0.270–0.326 | — | — |
| recall mix → 240 | 0.000–0.380 | 0.125–0.134 | — | — | — |

Distractors (G1; G1 $b_c=-3$; G1 + action): distract16 0.501–0.534, 0.516–0.527, 0.526–0.538; distract64 0.118–0.131, 0.477–0.499, 0.126–0.133. Regression with U(1) action: binding4 pc 0.996–0.997, compose 0.997–0.998 (both orders ≥ 0.996), role 0.994–0.997, kk 0.811–0.984, transform20 1.000. Context-gate start $b_a$ = 0 / +1 / +4: compose 0.486–0.503 / 0.997–1.000 / 0.998–1.000; kk 0.338–0.339 / 0.616–0.953 / 0.623–0.979; role 0.957–0.998 / 0.995–0.999 / 0.997–0.998.

**SO(4) action (E29).** Closed quaternion form, G1, N = 28. tp_heldout (3,000 steps): SO(4) 0.286–0.346, U(1) 0.277–0.336. At 1,000 steps: chain4 0.474–0.709 (U(1) 0.763–0.771); transform_perm20 1.000; binding4 pc 0.990–0.995; compose key_op 0.999–1.000; role 0.978–0.995.

### 16.5 Stage 1b.0 (pending) · 16.6 Stage 1b (pending)

**Template for every result slot:** failed gates first, with value and threshold; passed gates; verdict; consequences (E-row relabels and affected claims); deviations from the preregistration with their data; report path, code hash, test-file hash.

## Appendix A. Consolidated equations (§4 is normative)

$$\rho_t=(1-a_t)\rho_{t-1}+a_te^{\mathrm i\phi[x_{t-1}]},\quad f_t=\rho_t/\lvert\rho_t\rvert\ (\text{fallback }f_{t-1}),\quad w_t=B[x_t]\odot f_t$$
$$q_t=(1-c_t)\,\mathcal A_t(q_{t-1})+c_te^{\mathrm i\phi[x_t]},\quad \mathcal A_t(q)=q\odot e^{\mathrm i\psi[x_t]}\ \ (\text{or } \exp(a)\,v\,\exp(b)\text{ per block})$$
$$z\leftarrow e^{\mathrm i\omega\Delta t}z,\qquad z\leftarrow z+\Delta t\big[(\mu-\beta\lvert z\rvert^2)z+\widetilde C_tz+w_t\big]\qquad(\times K)$$
$$y_T=W_o\big[z_T,\ z_T\odot e^{-\mathrm i\phi[x_T]},\ z_T\odot\overline{\tilde q_T},\ z_T\odot\overline{\tilde q_T}\odot e^{-\mathrm i\phi[x_T]}\big]^{\mathbb R}+b_o$$
$$\Theta\leftarrow\Theta-\eta\nabla\mathcal L,\qquad A\leftarrow\mathcal P(A,\mathcal H)\ \text{every }S\text{ steps (Stage 2+)}$$

Omitted safeguards and their homes: frame fallback (§4.4); query normalization (§4.7); gate modes (§4.4); top-k and grace-period edges (§4.8–§4.9); monitoring (§5); reset (§4.1). All of it runs under compute, memory and structure budgets enforced by the runtime.

## Appendix B. Glossary

| Term | Meaning |
|---|---|
| key-blind | a model that ignores which key was queried |
| rung | one model in the ladder (§7) |
| action | a learned group element applied to a held register by a token (§4.5) |
| dev seed | seeds 100–102, development only |
| sealed test | the single preregistered evaluation of a gated stage |
