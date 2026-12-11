# Unified Computational Architecture, revision 13: adaptive geometric dynamical fabric

Status: **proposal, not canonical** (preregistered gate failed on T1, 2026-12-09; see §8). Rev13.1 (§9), which adds phasor binding, is under a separate preregistered confirmation. Date: 2026-12-09. Supersedes revision 12.5 as the target architecture if and only if the preregistered geometry experiment passes (`osc/experiments/preregistration_geometry.json`, canon rule: T1, T2, T4 and T5 all pass). Evidence: `docs/current/UCA-Rev13-Geometry-Report.md`. Revision 11 stays in force for resource-bounded synthesis; revisions 12 and 12.5 are kept as history.

## 0. What changed from 12.5, and why

The rev12.5 dry run found that the ω = 0 control matched the full oscillator, that amplitude carried nothing, and that the direction of each unit's 2-D state carried the stored information. Revision 13 states the substrate in those terms:

| Rev12.5 claim | Rev13 claim |
|---|---|
| primitives are oscillators | primitives hold a **geometric state**: a direction (and optionally a magnitude) in a small space; rotation is one optional operator on it |
| phase relationships carry information | **relative orientation** carries information; $Q_{ij}=z_i\bar z_j$ reads it and is invariant to a common rotation |
| oscillation is the candidate mechanism | **near-unit-modulus geometric memory** is the candidate mechanism. This is already well established for long memory (IRNN, Le et al. 2015; uRNN, Arjovsky et al. 2016; LRU, Orvieto et al. 2023; research/02), so it is a baseline property, not a contribution. Whether our units remember through neutral dynamics or through attractors is untested (needs a fixed-point / Jacobian check) |
| H2: oscillation beats conventional dynamics | H2 split: **H2a** geometric state beats the best conventional memory (chrono-initialized GRU, identity RNN, orthogonal RNN, LRU) on tasks *beyond* plain delayed recall, where near-unit memory is known to tie; **H2b** rotation adds value over geometric state (ω-sweep, R vs Cf) |

Name policy (from the second review of the dry run): the substrate is called "geometric" or "complex-state recurrent" in every preregistration. "Oscillatory" is used only after a preregistered test shows rotation helps (H2b).

## 1. The fabric (unchanged structure)

$\mathcal F_t=(V,G_t,Z_t,\Theta_t,M_t)$ with fast activity, medium parameter and slow structure timescales, the routing vs plasticity distinction, budgets, and governance exactly as in rev12.5 Sections 2, 5, 8, 9, 12–14. Only the primitive and the hypotheses change.

## 2. Geometric primitive

$z_i\in\mathbb C$ (generalizable to $\mathbb R^d$ with a group action):
$$z_i^{t+1}=z_i^t+\Delta t\big[(\mu_i-\beta_i|z_i|^2)z_i+\mathrm i\,\omega_i z_i+\textstyle\sum_j\widetilde C_{ij}z_j+B_iu_t\big]$$
with $\omega_i$ optional (default 0, learnable only in H2b arms). **Integrator caution (research/02):** forward Euler multiplies $|z|$ by $\sqrt{1+\omega^2\Delta t^2}$ per substep, so a nonzero ω adds growth as well as rotation. Every H2b comparison must apply the rotation exactly ($z\leftarrow e^{\mathrm i\omega\Delta t}z$) or use an IMEX scheme (coRNN, LinOSS). Variants under test: unit-modulus states (direction only, model N), relational-only readout (model Hq), frozen random coupling (model Fz).

## 3. Readout

Default relational readout: $Q_{ij}$ on the active edges, alone (Hq) or with raw coordinates (H). A readout of raw coordinates depends on absolute orientation by construction; that dependence is a property of the readout, not evidence about the dynamics.

## 4. Hypotheses

| | Evidence required |
|---|---|
| H1 learnability | reaches the task on graded recall at matched budget |
| H2a geometric memory | best geometric model beats the best conventional baseline (chrono-init GRU, IRNN, ORNN, LRU) at matched parameters, ≥ 5 seeds (≥ 10 for gates, research/03), on distractor-filled delays, extrapolation to longer delays, or multi-item capacity. Plain delayed recall is expected to tie |
| H2b rotation | with exact rotation, an ω-sweep arm beats ω = 0 on tasks where frequency carries signal (sinusoid frequency discrimination, cue-free interval timing, continuous-signal delay, phase-coded binding; research/02). Optimization stability at long delays is reported separately |
| H3 relational orientation | Hq is invariant to global rotation while coordinate readouts are not; and Hq or H beats coordinate readouts on a task needing relations |
| H4 economy | gains survive resource matching |
| H5 structural utility, H6 joint utility | as rev12.5 (factorial F00–F11), on the geometric primitive |
| H7 transformation | the substrate learns tasks that transform stored information, not only recall it |

## 5. Standing controls (mandatory in every Stage-1+ comparison)

GRU (default and chrono-initialized gate biases, Tallec & Ollivier 2018), identity-initialized ReLU RNN, orthogonal-initialized RNN, LRU (complex diagonal, ring init with |λ| initialized in [0.9, 0.999], phase ≤ π/10: a tuned choice close to ω = 0, not the paper default and not a constraint), R (ω = 0), N (unit modulus), Hq (relational only), Fz (frozen coupling). Optional: expRNN, coRNN, LinOSS. Rewiring nulls follow research/03: diagonal fixed, within-row permutation, degree-preserving swaps, reciprocal pairs kept, readout edges frozen. Deferred to the next preregistration: ω-sweep with exact rotation, retrained rewiring, time-to-threshold gates, graded binding with a drop rule.

## 6. Roadmap

| Stage | Content |
|---|---|
| 0 | rev12 smoke (done) |
| 1a | geometry experiment: is the advantage geometric? (this revision's gate) |
| 1b | H2a/H2b/H3/H7 with time-to-threshold, 5 seeds, ω-sweep, retrained rewiring |
| 2–5 | as rev12.5 (adaptive fabric, organization, development, integration) on the geometric primitive, with order-parameter logging from Stage 2 |
| 6 | emergent-scale program (theory doc): coarse-graining autonomy, cross-scale intervention, self/other distinction, resonance ablation |

## 7. Relation to the working theory

Rev13 is the candidate substrate for the Emergent Relational Fabric Hypothesis (`emergent-relational-fabric-hypothesis.md`). Rev13's question (is low-level memory geometric rather than oscillatory?) and the theory's question (does resonance help higher-order integration?) are different experiments. A null result for rotation in delayed recall does not settle the second.

Two additions follow from the theory, both analysis-only (no architecture change):

- **Structural modes**: the Laplacian of $|C|+|C|^\top$ for topology alone, or the connection Laplacian of the Hermitian part $(C+C^\dagger)/2$ to keep the coupling's phase (Singer & Wu 2012). The magnetic Laplacian encodes edge *direction*, not the coupling's phase (research/03). Either way the rotational (anti-Hermitian) part is lost, so dynamical modes come from the Jacobian or DMD.
- **Order-parameter instrumentation**: every Stage-2+ run logs candidate collective variables (mode projections) so that the autonomy test ($q_{t+1}\approx H(q_t,u_t)$ against random-projection and full-state baselines) and cross-scale interventions can be run after the fact. This is rev12.5 §6's diagnostic, made a standing log.

- **Latent rehearsal is the one endogenous-cognition test cheap enough for Stage 1b**: insert $K\in\{0,4,16\}$ input-free steps between the query and the answer on the transformation task (H7), giving every baseline the same steps. It counts only if geometric models gain more from the extra steps than conventional ones. The rest of the endogenous track (counterfactual simulation, internal correction, adaptive halting, inner language) waits until Stage 3.

Hypotheses H8–H10 (cross-scale integration, recursive representation, functional self-model) live in the theory document. They enter a preregistration only after Stage 3 shows causally effective functional organization.

## 8. Results of the gating experiment

Report: `docs/current/UCA-Rev13-Geometry-Report.md`. 135 runs, 3 seeds, 400 steps.

| Criterion | Result |
|---|---|
| T1 not oscillation | **fail** (R recall120 0.508 vs Cf 1.000; R's training cycles between permutations and does not converge; confounded by Euler growth) |
| T2 direction, not amplitude | pass |
| T4 relational robustness is the readout | pass |
| T5 amplitude unnecessary | pass |

Also observed: the LRU ties the best geometric models on recall (H2a not supported there); linear-readout models fail transformation (≈ 0.26); no model binds. The plateaus equal a key-blind "most frequent shown value" strategy: 0.5625 at 2 pairs and 0.4121 at 4 pairs (exact).

## 9. Rev13.1: phasor binding (development, then confirmation)

Both failures share one cause: the answer depends on an interaction between stored content and the final token, which a linear readout of an additively driven state cannot form. Rev13.1 adds two geometric operators to the primitive (`osc/osc/geo2.py`):

- **bind-write**: $w_t=B[x_t]\,e^{\mathrm i\phi[x_{t-1}]}$, so each input is written in the frame of the input before it;
- **unbind-readout**: the readout also sees $z\,e^{-\mathrm i\phi[x_T]}$, the state rotated back by the final input.

This is phasor (FHRR / holographic) binding (Plate 1995; Kanerva 2009; Frady et al.), and it makes rev13's "rotation as transformation" concrete. In this scheme binding is rotation by the key, unbinding is rotation back, and modular addition is rotation by the operator. Development on seed 0 (not evidence): binding4 0.40 → 0.92–0.997, transform20 0.29 → 1.000. Ablation: binding needs both operators, transformation needs only unbind-readout; latent rehearsal did not help. Confirmation: `osc/experiments/preregistration_geo2.json`, fresh seeds 10–14, every model at 1,000 steps. Criteria: C1 ≥ 0.99 on every task; C2 binding4 ≥ best conventional + 0.10; C3 removing each operator costs ≥ 0.30 on its task; C4 phase randomization costs ≥ 0.30 and amplitude scramble ≤ 0.05. Report: `docs/current/UCA-Rev13.1-Confirmation-Report.md`.

**Provided vs learned (emergence boundary).** Rev13.1 *provides* the mathematical operations: binding by rotation, unbinding by inverse rotation, and the geometric representation. It *learns* what each token's angle is, which bound content matters, and how the readout uses it. Under the working theory, what must eventually be learned or emerge is *what* to bind, *when* retrieval is useful, what representations mean, and the higher-order organization. Supplying primitive operations is compatible with the theory. Prescribing which pairs bind would not be.

Caution: bind-write uses the previous token by construction, a one-step structural prior. Its generality must be shown on tasks it was not designed for (multi-hop binding, binding with distractors, variable gaps between key and value).
