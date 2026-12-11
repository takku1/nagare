# Unified Computational Architecture, revision 12: a learned nonlinear coupled-oscillator substrate

Status: **proposal under smoke test**. Date: 2026-12-09. Revision 11 (`unified-computational-architecture-rev11.md`) stays in force for resource-bounded synthesis; nothing here retracts its results. Code: `Z:\ldgn\osc\`. Smoke report: `docs/current/UCA-Rev12-Smoke-Report.md`.

## 0. What changes, and what does not

Revision 11 made **construction and verification** the primitive. A task arrives, a search builds a derivation, a verifier checks it, and a ledger charges each event. That is a sound architecture for program synthesis, and its evidence stands (phase 11.1 passed; learned ordering was not admitted).

Revision 12 asks a different question: **can learned, interacting oscillatory dynamics serve as a general-purpose computational substrate?** Problem solving would then be something the substrate learns, not something an outer search performs. The primitive becomes **coupled dynamical interaction**.

| Design | Primitive | Unit of the architecture |
|---|---|---|
| Revision 11 | construction and verification | a task |
| Neural reframing (considered, not adopted) | state transformation | a state transition |
| Revision 12 | coupled dynamical interaction | an evolving oscillatory state |

**Kept from revision 11**, moved to the layers where they still fit (Section 5): the resource ledger, evidence tracking where operations are exact, integrity rules, matched baselines and preregistration, and slow structural learning (module extraction, qualification, retirement).

**Not claimed.** The motivation is a model of mind-like ongoing activity, but consciousness, criticality and "harmonic" properties are **not** success criteria. Each property of the dynamics is a variable to measure. A claim about what the substrate does needs an intervention showing it depends on that property.

## 1. The unit: a resonant computational unit

A unit's state is complex, $z_i=a_ie^{\mathrm i\phi_i}$, stored as two reals $(a_i\cos\phi_i,\ a_i\sin\phi_i)$. Candidate information-bearing properties are amplitude, phase, natural frequency, damping, coupling and synchronization. These are roles to test, not meanings assigned in advance.

## 2. Dynamics

A network of $N$ coupled Stuart–Landau oscillators, driven by input $u(t)$:
$$\dot z_i=(\mu_i+\mathrm i\omega_i-\beta_i|z_i|^2)\,z_i+\sum_jC_{ij}z_j+B_iu(t),$$
with learned growth or damping $\mu_i$, natural frequency $\omega_i$, amplitude regulation $\beta_i\ge0$, complex coupling $C\in\mathbb C^{N\times N}$ and complex input weights $B$. Discretized by explicit Euler with step $\Delta t$ and $K$ substeps per input symbol:
$$z^{(k+1)}=z^{(k)}+\Delta t\,\big[(\mu+\mathrm i\omega-\beta|z^{(k)}|^2)\odot z^{(k)}+Cz^{(k)}+Bu_n\big].$$
$C$ plays the role of a weight matrix, but the system is evolved repeatedly instead of applied once per layer. $\beta=0$ gives the linear oscillatory network (a control).

**Sparse adaptive coupling (variant F).** Each unit keeps its top-$k$ couplings by magnitude in every forward pass; gradients reach the kept entries.

## 3. Readout and training

$$p(x_{n+1}\mid x_{\le n})=\mathrm{softmax}\big(W_o\,\Phi(Z_n)+b_o\big),$$
where $Z_n$ is a window of internal activity. $\Phi$ is an experimental variable:
- **activation:** $[\mathrm{Re}\,z,\mathrm{Im}\,z]$ at the readout time;
- **spectral:** per-unit magnitudes of the discrete Fourier transform over the last $W$ substeps;
- **combined:** both.

What each readout keeps: activation keeps instantaneous amplitude **and phase**; DFT magnitudes keep frequency content but discard phase, so two signals differing only in relative phase look identical (model D is that deliberate ablation); combined keeps both. Two phase-preserving readouts join in the full study (Section 8): the **complex DFT**, and **edge products** $Q_{ij}=z_i\bar z_j=a_ia_je^{\mathrm i(\phi_i-\phi_j)}$ on active coupling edges, which carry amplitude-weighted relative phase with no wrapping, at a cost linear in the number of edges.

A full invertible spectral transform followed by an unrestricted readout can be only a change of coordinates. So a spectral readout counts as a contribution only if it beats the activation readout at matched parameters.

Training: cross-entropy, Adam, gradient clipping. Inference cost (substeps × couplings evaluated) is logged per sequence, and may later enter the loss as $\lambda_cC_{\mathrm{compute}}$. Compute, numerical state energy and physical energy are distinct quantities; only the first is charged.

## 4. Corrections adopted from review

| Assumption | Correction |
|---|---|
| Eigenvalues are the modes | Eigenvalues give modal dynamics; eigenvectors give modal structure |
| Every operating point has a modal basis | A Jacobian may be defective, non-normal or fast-varying |
| A linear resonant term makes the network harmonic | Oscillation and useful nonlinear coupling must be shown (model B vs C) |
| Spectral readout is essential | It is a variable (models C, D, E) |
| Criticality is required | Stable, transient and oscillatory regimes are all measured |
| Compute equals energy | Distinct quantities (Section 3) |
| "Harmonics" for any spectral peak | Harmonics are integer multiples $nf_0$ of a fundamental. Eigenvalues of a coupling matrix or Jacobian give **modes**, whose frequencies need not be integer ratios; "harmonic" is used only when locked integer ratios are measured |
| Raw phase differences $\phi_k-\phi_{k'}$ as features | They wrap on $[-\pi,\pi)$ and are undefined when an amplitude is near 0. Phase quantities use complex coordinates $z_k\bar z_{k'}$ or amplitude-weighted coherence; the spectral readout uses DFT magnitudes, which do not wrap; a phase scramble of a near-zero unit is harmless by construction |
| One word "mode" for three things | **Structural modes** (eigenvectors of the coupling $C$), **dynamical modes** (of the full-system Jacobian, or estimated by DMD/Koopman from trajectories) and **temporal frequencies** (DFT of a unit's signal) are distinct and named separately. Eigendecomposition and DMD are diagnostics only, never inside the forward pass, until evidence shows the model benefits |
| Jacobian eigenvectors as a fixed modal basis | Valid only near a fixed point with a slowly varying Jacobian. Any modal measurement names its basis: eigenvectors of the learned coupling $C$ (fixed after training), or data-driven modes (DMD/Koopman) estimated over a stated window |

## 5. Three timescales and governance

| Timescale | What changes | Source |
|---|---|---|
| fast (every substep) | oscillator states, collective patterns | new core (Sections 1–3) |
| medium (training updates) | $\mu,\omega,\beta,C,B,W_o$ | conventional optimization |
| slow (across experience) | which modules exist: extraction, qualification, promotion, retirement | revision 11, Section 5 |

Governance across all three, adapted from revision 11: resource accounting (substeps, couplings, memory per sequence), numerical stability monitors (state norm, NaN), evidence only where an operation is exact, and integrity of the experiment (fixed seeds, matched baselines, preregistered gates, code hash). Revision 11's decomposition and refinement remain available as higher-level capabilities; they do not drive the fast dynamics.

## 6. Models compared

| Model | Dynamics | Readout |
|---|---|---|
| A | conventional recurrent network (GRU) | activation |
| B | linear oscillatory network ($\beta=0$) | activation |
| C | nonlinear coupled oscillators | activation |
| D | nonlinear coupled oscillators | spectral |
| E | nonlinear coupled oscillators | combined |
| F | adaptive sparse coupled oscillators | combined |
| G (full study) | nonlinear coupled oscillators | activation + complex DFT |
| H (full study) | nonlinear coupled oscillators | activation + edge products $Q_{ij}$ on each unit's top-$k$ coupling edges |

Matched parameter counts (within 15%), training budgets and logged inference cost. A–F are the frozen smoke models (`osc/models.py`); G and H live in `osc/models_full.py`, share the same dynamics (a unit test checks equality), and have passed a dry run (`osc/experiments/dryrun_full.py`). Unit tests: `osc/tests/` (20).

## 7. Smoke test (preregistered before the first run)

Purpose: decide whether the substrate is **worth a full study**, not whether it works in general. Code: `osc/experiments/smoke.py`; gates and settings frozen in `osc/experiments/preregistration_smoke.json`.

Tasks (synthetic, chance $=1/8$):
- **delayed recall:** a symbol, then a delay of blanks, then a query; answer the symbol;
- **associative binding:** four key–value pairs, then a query key; answer its value.

Interventions on the trained models, applied once mid-sequence and then the dynamics continue:
- **phase scramble:** each unit's phase rotated by an independent random angle, amplitudes kept;
- **amplitude scramble (control):** each amplitude scaled by a random factor in $[0.5,1.5]$, phases kept.

Gates (means over seeds):
| Gate | Criterion |
|---|---|
| G1 stable | every oscillator run finishes with no NaN and max $|z|<10^3$ |
| G2 learnable | model C reaches accuracy $\ge0.5$ on both tasks |
| G3 parity | the best oscillator model (B–F) is within 0.10 of model A on each task |
| G4 phase used | a phase scramble lowers model C's accuracy by $\ge0.10$ on delayed recall |

**Verdict rule.** Worth a full study if G1–G4 all pass. Otherwise the report names the failing gates and what they imply. Model B vs C (does nonlinearity help) and C vs D vs E (does the readout matter) are descriptive at smoke scale.

## 8. If the smoke test passes: the full study

The substrate stays minimal, $z_{t+1}=F_\theta(z_t,u_t)$ and $y_t=R_\psi(z_{\le t})$; ledger, evidence and qualification surround it and never drive internal operations. Every addition is admitted only by a measured improvement. Four hypotheses, in order:

| Hypothesis | What must be shown | Smoke-test proxy |
|---|---|---|
| H1 learnability | the oscillatory substrate learns basic sequence transformations | G2 |
| H2 dynamical utility | oscillatory recurrence beats ordinary recurrence | G3 is parity only; H2 needs a win over A |
| H3 phase utility | phase relationships carry behaviorally useful information | G4 |
| H4 computational economy | any gain survives resource-matched comparison (parameters, substeps, wall time) | logged, not gated |

Criticality, integer harmonic ratios, consciousness-related properties and emergent structure are later research questions, not criteria.

Add sequence prediction on a small corpus, compositional generalization (held-out combinations), and long-context retention; parameter-matched GRU, transformer and recurrent mixture-of-experts baselines; synchronization (amplitude-weighted coherence), frequency selectivity, and modal spectra in a named basis (Section 4) as measurements; and the slow structural layer only after the fast layer learns.

## 9. Evidence ledger

| Claim | Evidence | Status |
|---|---|---|
| Revision 11 results (replay, 10.2, phase 11.1) | revision 11 Section 9; `docs/current/` | stand |
| Oscillator substrate is learnable and competitive at smoke scale | smoke test, Section 7 | see report |
