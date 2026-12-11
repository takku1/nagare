# Unified Computational Architecture, revision 12.5: adaptive computational fabric with learned nonlinear dynamics

Status: **superseded as target by revision 13 / 13.1** (see `unified-computational-architecture-rev13.md`); kept as history. Research corrections in `research/`. Date: 2026-12-09. Revision 12 (`unified-computational-architecture-rev12.md`) and its frozen smoke test are unchanged and are Stage 0 of this roadmap. Revision 11 stays in force for resource-bounded synthesis. Code: `Z:\ldgn\osc\`. Dry-run report: `docs/current/UCA-Rev12.5-DryRun-Report.md`. Review log: `reviews/rev12-review-decisions.md`.

## 0. Purpose

A general-purpose, trainable computational substrate in which information processing comes from the evolution and interaction of distributed primitives, instead of from task decomposition, search and refinement.

| Component | Responsibility |
|---|---|
| Fabric | the medium in which computation occurs |
| Dynamics | how information evolves |
| Organization | the structures that develop through learning |
| Governance | the constraints on computation and adaptation |

Oscillatory dynamics are a candidate implementation, not a permanent restriction. **Central hypothesis:** jointly learning computational dynamics and computational organization may give more reusable, adaptable and resource-efficient computation than learning parameters inside a fixed architecture. No claim of consciousness, mathematical novelty, emergent intelligence or superior performance is made without experimental evidence.

### 0.1 Corrections made when this revision was written

| Point in the proposal | Correction |
|---|---|
| Global phase rotation as an intervention (Section 18) | With an activation readout of $(\mathrm{Re}\,z,\mathrm{Im}\,z)$ the output depends on absolute phase by construction, so a global rotation **must** change it; that tests the readout, not the dynamics. The test is informative only for readouts invariant to a common rotation ($|z|$, DFT magnitudes, $Q_{ij}$), or when the rotation is applied mid-sequence and the dynamics given time to respond. Both are logged; the interpretation follows this rule |
| Hard neighborhood budget $\sum_j\mathbf 1[g_{ij}\ne0]\le k$ | Not differentiable. Implemented as a top-$k$ selection on gate scores, with gradients through the kept gates (as in model F); a soft penalty is a separate, declared proxy |
| "Remove oscillatory rotation" | Defined as the control $\omega_i=0$ for all $i$ (model R), retrained, with every other setting matched |
| Correlation plasticity $e_{ij}\leftarrow\rho e_{ij}+\mathrm{Re}(z_i\bar z_j)$ | Unbounded under synchrony. Every structural rule clips $\lvert e_{ij}\rvert$, keeps the edge budget fixed (replacement, not growth), and logs turnover; synchronization collapse is a monitored failure (Section 17.2) |
| Smoke tasks as evidence for H1 | Revision 12's delayed recall reached ceiling for every model, including the GRU, and binding stayed near 0.41 for every model, so neither task separates the models at that budget. Stage 1 needs harder and graded tasks (Section 19) |

## 1. Overview

The fabric is not a predetermined sequence of transformations. Its computational graph may be recurrent, parallel, sparse, overlapping and dynamically selected. Adaptive organization and consolidation are staged research extensions, not demonstrated capabilities.

## 2. The fabric

$$\mathcal F_t=(V,G_t,Z_t,\Theta_t,M_t)$$

| Symbol | Definition |
|---|---|
| $V$ | population of primitives (fixed size initially; growth and removal deferred) |
| $G_t$ | current interaction topology |
| $Z_t=(z_1(t),\dots,z_N(t))$, $z_i\in\mathbb R^{d_i}$ | distributed state |
| $\Theta_t$ | learned dynamical and interaction parameters |
| $M_t$ | optional persistent memory and consolidated organization |

State persists across input steps; reset boundaries are part of each protocol. Primitives have no predetermined semantic function; specialization, if any, must be shown.

## 3. Primitives

$$z_i^{t+1}=f_{\theta_i}\Big(z_i^t,\ \sum_{j\in\mathcal N_i^t}m_{\theta_{ij}}(z_i^t,z_j^t),\ u_i^t\Big)$$

Primitives start homogeneous to isolate the dynamics; heterogeneity comes later under controlled comparison. No primitive is assumed to correspond to a concept, token, function or reasoning step.

## 4. Oscillatory dynamics (candidate primitive)

$z_i=a_ie^{\mathrm i\phi_i}=(a_i\cos\phi_i,\ a_i\sin\phi_i)$, with
$$\dot z_i=(\mu_i+\mathrm i\omega_i-\beta_i|z_i|^2)z_i+\sum_jC_{ij}z_j+B_iu(t).$$
Discretized by an explicitly specified operator $Z_{t+1}=\Psi_{\Delta t}(Z_t,C_t,\Theta,u_t)$; scheme, step size, precision and stability constraints are part of each experiment (currently explicit Euler, $\Delta t=0.1$, two substeps per input, float32). Complex state does not make a system oscillatory; oscillation is measured. Amplitude, phase, frequency and damping are possible degrees of freedom whose roles must be shown.

## 5. Topology and adaptive connectivity

$G_t=(V,E_t)$. With permitted mask $A$ and dynamic gates $g_{ij}(t)=\mathcal G_\eta(z_i,z_j,u)$:
$$\widetilde C_{ij}(t)=A_{ij}\,g_{ij}(t)\,C_{ij},\qquad \dot z_i=f_{\theta_i}(z_i)+\sum_j\widetilde C_{ij}(t)z_j+B_iu(t),$$
under an active-neighborhood budget $k$ (top-$k$, Section 0.1).

| Mechanism | What changes |
|---|---|
| parameter learning | interaction strengths $C$ |
| dynamic routing | which interactions are active ($g$) |
| structural plasticity | which interactions are available ($A$) |

These are not conflated: routing is not structural learning, which requires a persistent change to $A$.

## 6. Collective computation and modes

$Z(t)=\sum_kc_k(t)v_k$, $c_k=a_ke^{\mathrm i\phi_k}$, in an explicitly named basis. **Structural modes** (of connectivity operators), **dynamical modes** (of the system's evolution: local Jacobian, DMD, Koopman) and **temporal frequencies** (DFT of trajectories) are distinct. For nonlinear or nonstationary systems a global basis may not exist; these are diagnostics, not forward-pass components. "Harmonic" is reserved for demonstrated integer ratios.

**Relative phase.** $Q_{ij}=z_i\bar z_j=a_ia_je^{\mathrm i(\phi_i-\phi_j)}$ keeps relative phase, weights it by amplitude, avoids wrapping, is invariant to a common rotation, and is computed on active edges only. Its utility is tested, not assumed (model H).

## 7. Functional organization

A functional structure is $\mathcal C_k=(V_k,E_k,\Theta_k,\mathcal I_k)$, with $\mathcal I_k$ the conditions under which it activates; structures may overlap. Existence must be shown by causal intervention against size-matched control subnetworks, not by clustering or visual patterns.

| Level | Description |
|---|---|
| transient | an active dynamical pattern |
| latent | reconstructible from learned connectivity |
| consolidated | has dedicated parameters, connectivity or memory |

Consolidation has maintenance and opportunity costs; a structure is kept only when measured reuse value pays for it.

## 8. Timescales

| Timescale | Update |
|---|---|
| fast (activity) | $Z_{t+1}=F_\Theta(Z_t,G_t,u_t)$ |
| medium (parameters) | $\Theta_{n+1}=\Theta_n-\eta\nabla_\Theta\mathcal L_n$ |
| slow (structure) | $G_{s+1}=\mathcal P_\xi(G_s,\mathcal H_s)$, $\mathcal H_s$ = activity, utility and resource history |

Separation is enforced by the implementation; learning the timescale policy is a later question.

## 9. Structural plasticity

$G_{s+1}=\mathcal P_\xi(G_s,Z_{\le s},U_s)$. Candidate signal and update:
$$e_{ij}^{t+1}=\mathrm{clip}\big(\rho e_{ij}^t+\mathrm{Re}(z_i^t\bar z_j^t)\big),\qquad \Delta C_{ij}=\eta\,r_t\,e_{ij}^t-\lambda C_{ij}.$$
Correlation is not evidence of usefulness, and unregulated correlation learning risks synchronization collapse, unstable feedback and lost diversity. Constraints: connectivity and compute budgets, numerical stability, minimum exploratory capacity, no uncontrolled growth, adaptation costs charged, and every change reversible. First form: edge **replacement** within a fixed budget. Population growth, heterogeneous primitive creation and module synthesis are deferred.

## 10. Input and readout

$u_t=E_\psi(x_t)$; bounded internal steps $Z_{t+1}=F_\Theta(Z_t,G_t,u_t)$; $y_t=R_\varphi(\Phi(Z_{\le t},G_t))$. All temporal readouts are causal.

| Readout | Keeps | Model |
|---|---|---|
| activation | instantaneous amplitude and phase | C |
| DFT magnitude | frequency content (phase removed: an ablation) | D |
| complex DFT | frequency content and phase | G |
| relational | relative-phase edge products | H |
| combined | activation and spectral features | E, F |

Spectral readout is not required; a conventional readout suffices if the computation happens in the dynamics.

## 11. Language modeling as an application

Each token gives $u_n=E_\psi(x_n)$; the fabric runs $K_n$ internal steps $Z_{n,k+1}=F_\Theta(Z_{n,k},G_{n,k},u_n)$ with $Z_{n+1,0}=Z_{n,K_n}$, and
$$p(x_{n+1}\mid x_{\le n})=\mathrm{softmax}\big(W_o\Phi(Z_{n,\le K_n})+b_o\big).$$
$K_n$ is fixed initially; adaptive computation comes later. No search trees, symbolic derivations or task solvers are required.

## 12. Objective

$\mathcal L_{\mathrm{pred}}=-\sum_n\log p_\Theta(x_{n+1}\mid x_{\le n})$; later $\mathcal L=\mathcal L_{\mathrm{pred}}+\lambda_cC_{\mathrm{compute}}+\lambda_mC_{\mathrm{memory}}+\lambda_sC_{\mathrm{structure}}$ with measured quantities or declared differentiable proxies, and hard limits $C_\bullet\le B_\bullet$ kept separate. Learnability experiments add no regularizers.

## 13. Consolidation (late stage)

A structure is a consolidation candidate when it shows reproducible contribution, causal importance, reuse across contexts, generalization beyond discovery, and positive resource-adjusted utility:
$$V(\mathcal C)=\mathbb E\Big[\sum_{h\ge1}\gamma^h\Delta U_h(\mathcal C)\Big]-C_{\mathrm{maint}}(\mathcal C).$$
This is revision 11's procedure qualification moved to the organizational level. Not implemented before learnability and structural utility are established.

## 14. Governance

Revision 11's ledger, admission rule, non-interference, certificates (only for formalized properties), lifecycle management and matched comparisons surround the substrate; they do not define its operations. $E_{\mathrm{state}}=\sum_i|z_i|^2$ is a measure of activity, not hardware energy. A stable spectral pattern certifies nothing about intelligence or consciousness.

## 15. Hypotheses

| | Required evidence | Scope |
|---|---|---|
| H1 learnability | the substrate learns basic computational transformations | substrate |
| H2 dynamical utility | oscillatory dynamics beat matched conventional dynamics on declared metrics | substrate |
| H3 phase utility | phase relationships make a measurable causal contribution | substrate |
| H4 economy | gains survive resource-matched comparison | substrate |
| H5 structural utility | adaptive organization improves performance, reuse or adaptation | fabric |
| H6 joint utility | oscillatory dynamics and adaptive organization are complementary | fabric |

A failure of H2 does not invalidate H5; a conventional dynamical fabric may still be valuable. Success of H2 does not establish H5.

## 16. Model families

**16.1 Dynamical study:** A (GRU), B (linear oscillators), C (nonlinear, activation), D (spectral magnitude), E (combined), F (sparse adaptive, combined), G (activation + complex DFT), H (activation + edge products), and the control R (C with $\omega=0$, Section 0.1). A–F are the frozen smoke models; G, H and R are in `osc/models_full.py`.

**16.2 Fabric study (factorial):** F00 conventional fixed, F01 conventional adaptive, F10 oscillatory fixed, F11 oscillatory adaptive. For a metric $J$ (higher is better), $\Delta_{\mathrm{joint}}=J_{11}-J_{10}-J_{01}+J_{00}$, reported with an uncertainty interval over seeds and under matched resources.

## 17. Evaluation

**Performance:** convergence, loss, seed variance; accuracy and perplexity; delayed recall and retention length; binding and interference; held-out combinations and lengths; learning speed and transfer; FLOPs, latency, memory, active edges.
**Dynamics:** state norms and failures; spectral concentration; amplitude-weighted coherence; perturbation response; effective dimensionality and synchronization collapse; state decay. Criticality, attractors and harmonics are diagnostics only.
**Organization:** recurrence across contexts, selectivity, overlap, edge turnover, consolidation benefit vs cost, forgetting, utility per active resource; all shown causally.

## 18. Interventions and ablations

| Intervention | Question |
|---|---|
| remove rotation ($\omega=0$, retrained: model R) | does rotation contribute? |
| remove nonlinearity (model B) | does nonlinear interaction contribute? |
| randomize relative phase, amplitude kept | is phase behaviorally relevant? |
| global phase rotation | does behavior depend on absolute phase? (interpretation per Section 0.1) |
| freeze dynamic routing | does context-dependent connectivity contribute? |
| freeze structural plasticity | does persistent reorganization contribute? |
| remove a candidate community vs a size-matched random one | does the structure do something? |
| restore a consolidated structure | can the capability be recovered? |
| randomly rewire matched edges | does learned topology matter? |
| reset persistent state mid-sequence | does temporal continuity contribute? |

Acute interventions and retrained ablations answer different questions; both are reported.

## 19. Roadmap (evidence-gated)

| Stage | Content | Status |
|---|---|---|
| 0 | frozen revision 12 smoke test | done; see `docs/current/UCA-Rev12-Smoke-Report.md` |
| 1 | validated dynamical substrate: harder graded tasks (longer delays, more pairs, held-out lengths), readouts G and H, control R, stable regimes | dry run done (Section 20) |
| 2 | adaptive fabric: bounded routing, edge replacement; factorial F00–F11 | not started |
| 3 | functional organization: communities, causal specialization, overlap, reuse | not started |
| 4 | developmental fabric: consolidation, structural memory, continual adaptation | not started |
| 5 | general integration: language modeling, multimodal input, BrainOS where evidence justifies | not started |

If oscillators show no utility, structural research proceeds with conventional primitives. If structural adaptation shows none, the fixed dynamical architecture is a valid result.

## 20. Dry run status

`osc/experiments/dryrun_fabric.py` exercises the Stage-1 and Stage-2 instruments end to end at tiny scale: models A, C, G, H, R; the interventions of Section 18 that need no new mechanism (relative-phase randomization, amplitude scramble, global rotation, state reset, random rewiring of matched edges); and the dynamics diagnostics (state energy, effective dimensionality, amplitude-weighted coherence). Findings: `docs/current/UCA-Rev12.5-DryRun-Report.md`. A dry run checks the instruments; its numbers decide nothing.

## 21. Exclusions (initial implementation)

Task decomposition or search trees; predetermined semantic modules; mandatory spectral readout; required harmonic ratios; criticality; consciousness objectives; autonomous population growth; symbolic machinery; full consolidation; a global eigendecomposition in the forward pass.

## 22. Relation to existing architectures

MLP (layered transformations), RNN (recurrent state), transformer (context-dependent interaction), mixture of experts (selection among fixed modules), reservoir computing (readout from often-fixed dynamics), adaptive graph networks, neural cellular automata. The proposed fabric adds joint evolution of activity and organization. No individual mechanism is new; the contribution, if any, is whether their integration helps.

## 23. Consolidated formulation

$$u_t=E_\psi(x_t),\quad Z_{t+1}=F_\Theta(Z_t,G_t,u_t),\quad y_t=R_\varphi(Z_{\le t},G_t),\quad \Theta_{n+1}=\mathcal U(\Theta_n,\nabla_\Theta\mathcal L_n),\quad G_{s+1}=\mathcal P_\xi(G_s,\mathcal H_s),$$
subject to $C_{\mathrm{compute}}\le B_c$, $C_{\mathrm{memory}}\le B_m$, $C_{\mathrm{structure}}\le B_s$. Structure shapes activity, activity drives learning, learning reshapes structure. The fabric is the foundation; oscillation is a candidate mechanism; functional organization is a candidate outcome; governance supplies constraints and evidence requirements; intelligence is a possible resulting capability, not a built-in operation.
