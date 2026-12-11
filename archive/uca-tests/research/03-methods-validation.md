# 03 — Methods validation against the literature

Date: 2026-12-09. Scope: the measurement and control methods in `emergent-relational-fabric-hypothesis.md`, `unified-computational-architecture-rev12.5.md` (Sections 0.1, 17, 18, 20) and `osc/osc/models_full.py` (`diagnostics()`, `rewire()`), plus the gate criteria in `osc/experiments/preregistration_geometry.json` / `geometry.py`.

Citation policy: every reference below was located at the URL given (publisher, arXiv, ACL Anthology or PMC record). "Unconfirmed" marks anything I did not locate at a primary source in this pass. I read abstracts and records, not every full text; claims about a paper's contents beyond its abstract are marked where they rest on my own reading or derivation.

Verdict summary:

| # | Method | Verdict |
|---|---|---|
| 1 | Effective dimensionality (participation ratio) | SOUND formula; NEEDS FIX in interpretation and controls |
| 2 | Amplitude-weighted coherence as collapse detector | NEEDS FIX (valid but blind to locked non-zero-lag states) |
| 3 | "Intervention vs size-matched random perturbation" rule | SOUND; refine the control |
| 4 | Coarse-graining autonomy test | SOUND in concept; NEEDS FIX in baselines |
| 5 | `rewire()` as the topology null | NEEDS FIX (wrong null, plus a readout confound in model H) |
| 6 | 3 seeds, "within 0.05" gates | NEEDS FIX |
| 7 | Laplacian for complex non-symmetric coupling | NEEDS FIX (the magnetic Laplacian does not keep the coupling's phase) |

---

## 1. Effective dimensionality

**What we do.** `diagnostics()` takes final states of a batch (eval_n = 1000 sequences), forms X = [Re z, Im z] (n × 2N), centres it, and returns PR = (Σλ)² / Σλ² of the sample covariance.

**Literature.**
- The participation ratio of the covariance spectrum is the standard global linear dimensionality measure in this field: Gao, Trautmann, Yu, Santhanam, Ryu, Shenoy & Ganguli 2017, "A theory of multineuronal dimensionality, dynamics and measurement", bioRxiv 214262, https://doi.org/10.1101/214262 (https://www.biorxiv.org/content/10.1101/214262).
- Recanatesi, Bradde, Balasubramanian, Steinmetz & Shea-Brown 2022, "A scale-dependent measure of system dimensionality", *Patterns* 3, 100555 (preprint https://doi.org/10.1101/2020.12.19.423618; open copy PMC9403367). Defines PR as a ratio of spectral moments and shows it is a global measure, with a scale-dependent generalisation for local structure.
- Chun, Canatar, Chung & Lee 2025, "Estimating Dimensionality of Neural Representations from Finite Samples", arXiv:2509.26560, https://arxiv.org/abs/2509.26560 (listed as ICLR 2026). PR is strongly biased at small n relative to dimension; they give a bias-corrected estimator (pip package `dimensionality`).

**Assessment.** The formula and the realification [Re, Im] are correct (PR over R^{2N}, range 1..2N). With N = 48 (2N = 96) and n = 1000, finite-sample bias is modest but not zero; it grows if N is scaled up. Four issues of interpretation:
1. **It measures input-conditioned representational spread at one time step, not dynamical dimensionality.** Final states across 1000 different sequences say how many directions the task inputs spread the end state over. Collapse of the dynamics over time (all trajectories converging to one low-dimensional orbit) needs PR over the trajectory (time × batch).
2. **Nuisance global phase inflates it.** Two states that differ only by a common rotation occupy two real dimensions. A model whose absolute phase varies with sequence length or noise gets a higher PR than one that does not, with no extra information. Report a phase-aligned PR as well (rotate each state by e^{-i arg Σ_i z_i}, or use the rotation-invariant Q features) so oscillatory and non-oscillatory models are comparable.
3. **No reference values.** PR means little without the PR of (a) the untrained model, (b) a shuffled-unit or Gaussian surrogate with the same per-unit variances (upper reference), and (c) normalised PR/2N for cross-size comparisons.
4. **Bias.** Use the Chun et al. corrected estimator, or at minimum hold n and 2N fixed across all compared models.

**Verdict:** SOUND formula; NEEDS FIX in interpretation and controls.
**Fix:** rename the current quantity `eff_dim_final` ("representational PR of final states"); add `eff_dim_traj` (PR over the last W substeps × batch), `eff_dim_aligned` (phase-aligned), `eff_dim_norm = PR/2N`; report against the untrained model; use the bias-corrected estimator or fixed (n, 2N).

## 2. Amplitude-weighted coherence

**What we do.** coh = mean over batch of |Σ_i z_i| / Σ_i |z_i| on final states; "near 1 means synchronization collapse".

**Literature.**
- Kuramoto order parameter r e^{iψ} = (1/N) Σ_j e^{iθ_j}: Kuramoto 1984, *Chemical Oscillations, Waves, and Turbulence* (Springer) — standard, but the book's DOI was not checked in this pass (**unconfirmed link**); the definition is restated in Acebrón, Bonilla, Pérez Vicente, Ritort & Spigler 2005, "The Kuramoto model: A simple paradigm for synchronization phenomena", *Rev. Mod. Phys.* 77, 137–185, https://doi.org/10.1103/RevModPhys.77.137.
- Pairwise phase locking over time (PLV): Lachaux, Rodriguez, Martinerie & Varela 1999, "Measuring phase synchrony in brain signals", *Human Brain Mapping* 8(4), 194–208 (open record https://pmc.ncbi.nlm.nih.gov/articles/PMC6873296). Uses surrogate data for significance.
- Metastability as the temporal variability of synchrony: Shanahan 2010, "Metastable chimera states in community-structured oscillator networks", *Chaos* 20, 013108, https://arxiv.org/abs/0908.3881 (the exact metastability formula was not read in this pass; the commonly used form is the time-variance of the order parameter).
- Coherence as a consequence of connectivity rather than a cause: Schneider, Vinck et al., *Neuron* 2021 (already cited in the hypothesis document; not re-checked here).

**Assessment.** The amplitude-weighted ratio is a legitimate generalisation of Kuramoto's r to Stuart–Landau-type states (it equals r when all amplitudes are equal). It detects **in-phase** collapse. It is blind or biased in four ways:
1. **Locked states with non-zero lags read as incoherent.** A two-cluster anti-phase state, a splay state or a travelling wave is fully frequency-locked and low-dimensional, yet gives r ≈ 0. A "synchronization collapse" monitor must catch these.
2. **Snapshot only.** One final time step cannot tell stable locking from a momentary alignment; synchrony is a temporal property.
3. **Amplitude weighting** lets a few large units dominate.
4. **No null.** For N random phases E[r] ≈ 1/√N (≈ 0.14 at N = 48); values must be read against that baseline, not against 0.

**Verdict:** NEEDS FIX — keep as one indicator, but it is not sufficient as a collapse detector.
**Fix:** (a) compute r(t) over the last W substeps; report its time mean and variance (metastability); (b) compute the N × N PLV matrix over that window, PLV_ij = |⟨e^{i(θ_i−θ_j)}⟩_t|, and report its mean off-diagonal value and the fraction of its spectrum in the top eigenvalue (catches locked non-zero-lag states); (c) report the unweighted r alongside the amplitude-weighted one; (d) report the random-phase baseline 1/√N; (e) define collapse jointly: high mean PLV **and** low `eff_dim_traj`, not r alone.

## 3. Decodability vs causal use

**What we do.** Rule (hypothesis doc, caution 2): "Every higher-order claim needs an intervention: perturb the candidate representation and show the predicted change in behavior, against size-matched random perturbations."

**Literature.**
- Belinkov 2022, "Probing Classifiers: Promises, Shortcomings, and Advances", *Computational Linguistics* 48(1), 207–219, https://aclanthology.org/2022.cl-1.7/ — probe accuracy shows information is present, not that the model uses it.
- Hewitt & Liang 2019, "Designing and Interpreting Probes with Control Tasks", EMNLP-IJCNLP, 2733–2743, https://aclanthology.org/D19-1275/ — control tasks and selectivity separate what the representation encodes from what the probe can memorise.
- Elazar, Ravfogel, Jacovi & Goldberg 2021, "Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals", *TACL* 9, 160–175, https://aclanthology.org/2021.tacl-1.10/ — remove the property (INLP) and measure behaviour change; probing accuracy did not correlate with task importance.
- Geiger, Lu, Icard & Potts 2021, "Causal Abstractions of Neural Networks", NeurIPS 34, https://arxiv.org/abs/2106.02997 — interchange interventions: set the candidate variable to its value from another input and check that output changes as the high-level model predicts. Theory: Geiger et al., "Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability", https://arxiv.org/abs/2301.04709 (JMLR 2025 version).
- Zhang & Nanda 2024, "Towards Best Practices of Activation Patching in Language Models: Metrics and Methods", ICLR 2024, https://arxiv.org/abs/2309.16042 — Gaussian-noise corruption pushes the model off distribution and changes conclusions; prefer in-distribution counterfactuals.
- Heimersheim & Nanda 2024, "How to use and interpret activation patching", https://arxiv.org/abs/2404.15255.

**Assessment.** The rule is well supported: it is the amnesic-probing / causal-abstraction position. "Size-matched random perturbation" is a necessary specificity control but not a complete one:
1. **Norm-matched isotropic random directions are a weak control.** In 2N dimensions most random directions fall in low-variance subspace, where the trained dynamics are insensitive, so almost any targeted direction "beats" them. Draw control directions from the state distribution (e.g. Gaussian with the empirical state covariance, or random directions inside the top-k PC subspace) and match the perturbation in variance explained, not only in norm.
2. **Off-distribution perturbations.** Additive noise, zeroing (`reset`) and per-unit random phase (`phase`) can break the model generically. Prefer interchange (resample) interventions: replace the candidate component with its value from another input.
3. **Predicted direction, not any change.** An interchange intervention predicts *which* output should appear; scoring only accuracy drop cannot tell "uses this variable" from "is fragile here".
4. **Probes, when used, need control tasks** (selectivity) per Hewitt & Liang.

**Verdict:** SOUND; refine the control definition.
**Fix:** restate the rule as: "Every higher-order claim needs (i) an in-distribution intervention (interchange/resample preferred over noise or zeroing) on the candidate component, (ii) a stated prediction of the resulting output, and (iii) comparison against ≥ 20 control perturbations matched in norm **and** in variance explained under the state distribution. Probes report selectivity against a control task."

## 4. Coarse-graining autonomy test

**What we do.** Predict q_{t+1} from (q_t, u_t); compare with (a) the same predictor on an equal number of random projections of Z, (b) prediction from the full Z_t. Pass: close to (b), clearly better than (a).

**Literature.**
- Barnett & Seth 2023, "Dynamical independence: Discovering emergent macroscopic processes in complex dynamical systems", *Phys. Rev. E* 108, 014304, https://arxiv.org/abs/2106.06511 — a macro variable is dynamically independent if its own past predicts its future as well as the micro past does; departure is measured by an information-theoretic "dynamical dependence" (conditional transfer entropy micro → macro). **Our test (q vs full Z) is a predictive version of this criterion.**
- Rosas, Mediano, Jensen, Seth, Barrett, Carhart-Harris & Bor 2020, "Reconciling emergences: An information-theoretic approach to identify causal emergence in multivariate data", *PLoS Comput. Biol.* 16(12), e1008289, https://doi.org/10.1371/journal.pcbi.1008289 — practical sufficient criterion Ψ = I(V_t; V_{t+1}) − Σ_j I(X_t^j; V_{t+1}) > 0 (V's self-prediction exceeds what the parts predict individually) and a "causal decoupling" criterion. (Formula from my reading of the paper; check the exact form before quoting.)
- Hoel, Albantakis & Tononi 2013, "Quantifying causal emergence shows that macro can beat micro", *PNAS* 110(49), 19790–19795, https://doi.org/10.1073/pnas.1314922110 (PMC3856819); Hoel 2017, "When the map is better than the territory", *Entropy* (preprint https://arxiv.org/abs/1612.09592; journal volume/pages **unconfirmed**). Effective information over intervention distributions on discrete transition matrices; awkward for continuous high-dimensional states.
- Schmid 2010, "Dynamic mode decomposition of numerical and experimental data", *J. Fluid Mech.* 656, 5–28, https://doi.org/10.1017/S0022112010001217; Brunton, Budišić, Kaiser & Kutz 2022, "Modern Koopman Theory for Dynamical Systems", *SIAM Review* 64(2), 229–340, https://doi.org/10.1137/21M1401243 (https://arxiv.org/abs/2102.12086). DMD gives the best-fit linear, autonomous low-dimensional description; a natural candidate q and a natural baseline.

**Assessment.** Conceptually sound and aligned with dynamical independence. Weaknesses:
1. **Persistence and slowness confound.** Slow variables are trivially predictable. Structural modes may be slow while random projections of an oscillating Z rotate at ω, so (a) loses for a reason unrelated to emergence. Score each candidate against its own persistence baseline (predict Δq, or skill = 1 − MSE/MSE_persistence) and normalise by Var(q).
2. **Random projections are a weak baseline.** Add PCA projections (max variance, not chosen for autonomy) and DMD projections (best linear autonomy). Real collective variables should beat PCA and approach DMD; beating random only is easy.
3. **Predictor capacity must be matched** across (q), (a), (b): same model class, same regularisation, cross-validated on held-out sequences.
4. **One-step only.** Autonomy should hold over a horizon: roll H forward h steps from (q_t, u_{t:t+h}) and compare with rolling the full model.
5. **Input leakage.** If q is mostly driven by u, the test passes trivially; report prediction from u alone as a further baseline.
6. **Information-theoretic check.** Report the residual gain from adding Z_t to (q_t, u_t) as the operational analogue of Barnett–Seth dynamical dependence; for a linear-Gaussian fit this is computable in closed form (per Barnett & Seth; derivation not checked here). Optionally compute Rosas Ψ with a Gaussian estimator.
7. **Thresholds.** "Nearly as well" and "clearly better" need preregistered numbers with CIs (see item 6).

**Verdict:** SOUND in concept; NEEDS FIX in baselines and scoring.
**Fix:** baselines = {persistence, input-only, random projections, PCA projections, DMD projections, full Z}; metric = held-out skill over persistence at horizons h ∈ {1, 5, 20}; matched predictor class; report dynamical dependence (gain from adding Z_t); for oscillatory models use demodulated or rotation-invariant q (|q| or q·e^{-iωt}).

## 5. Ablations and the rewiring null

**What we do.** Acute and retrained ablations are both reported (rev12.5 Section 18). `rewire()` takes the trained model, applies one random permutation to all N² entries of C_re and C_im (same permutation, so each complex value stays intact), and evaluates without retraining.

**Literature.**
- Morcos, Barrett, Rabinowitz & Botvinick 2018, "On the importance of single directions for generalization", ICLR 2018, https://arxiv.org/abs/1803.06959 — acute ablation of units and random directions; reliance on single directions tracks memorisation; class selectivity is a poor predictor of importance (a warning against selecting ablation targets by selectivity).
- Meyes, Lu, de Puiseau & Meisen 2019, "Ablation Studies in Artificial Neural Networks", arXiv:1901.08644, https://arxiv.org/abs/1901.08644 — lesion approach; redundancy gives robustness to damage.
- Maslov & Sneppen 2002, "Specificity and stability in topology of protein networks", *Science* 296(5569), 910–913, https://doi.org/10.1126/science.1065103 (https://arxiv.org/abs/cond-mat/0205380) — degree-preserving null by repeated edge swaps, keeping each node's in- and out-degree.
- Rubinov & Sporns 2011, "Weight-conserving characterization of complex functional brain networks", *NeuroImage* 56(4), 2068–2079, https://arxiv.org/abs/1103.5112 — weighted null model; that its algorithm is strength-preserving is from my prior knowledge and **not confirmed** in this pass.

**Assessment.** Acute vs retrained is the right split: acute tests whether the trained solution relies on the arrangement; retrained tests whether the arrangement is needed to *learn* the task. `rewire()` is a poor null for "does learned topology matter":
1. **It moves the diagonal.** Self-couplings C_ii act as per-unit growth/frequency terms (they add to μ + iω). Permuting them off-diagonal and pulling off-diagonal entries onto the diagonal changes local dynamics, not just topology.
2. **It destroys in/out strength and reciprocity.** Row and column sums, and the pairing of C_ij with C_ji (hence the Hermitian/anti-Hermitian split, see item 7), are all scrambled.
3. **It changes stability.** The spectrum of the linearisation moves; a loss can come from blow-up or decay, not from lost structure.
4. **Readout confound in model H/Hq.** `edges()` recomputes top-k partners from the rewired C, so the readout reads different unit pairs with weights trained on the old pairs. That drop is a readout mismatch, not a topology effect.
5. **Any acute perturbation hurts a trained network.** Without a matched non-topological perturbation (same Frobenius-norm change, e.g. adding noise or permuting within rows), "rewiring hurts" says little.

**Verdict:** NEEDS FIX.
**Fix — a ladder of nulls, each reported over ≥ 10 rewire seeds:**
- (N1) off-diagonal permutation, diagonal fixed;
- (N2) within-row permutation of off-diagonal entries (keeps each unit's out-strength and value distribution);
- (N3) Maslov–Sneppen double-edge swaps on the active-edge graph (top-k per row), keeping in- and out-degree, carrying the complex weight with the edge;
- (N4) for symmetric questions, swap reciprocal pairs (C_ij, C_ji) together to keep reciprocity;
- for every null, log the spectral abscissa of the linearised coupling before and after, and flag rewires that cross stability;
- freeze readout edge indices (H/Hq) to the pre-rewire set;
- compare every rewire against a norm-matched non-topological perturbation;
- the retrained version: retrain from scratch with the permuted mask/pattern fixed, matched steps.

## 6. Statistics: seeds and thresholds

**What we do.** 3 seeds (0, 1, 2); gates such as "mean accuracy of R ≥ mean of Cf − 0.05"; eval_n = 1000 per seed.

**Literature.**
- Henderson, Islam, Bachman, Pineau, Precup & Meger 2018, "Deep Reinforcement Learning That Matters", AAAI-18, https://doi.org/10.1609/aaai.v32i1.11694 (https://arxiv.org/abs/1709.06560) — seed variance alone can produce apparently different results; use significance testing and report seeds.
- Colas, Sigaud & Oudeyer 2018, "How Many Random Seeds? Statistical Power Analysis in Deep Reinforcement Learning Experiments", https://arxiv.org/abs/1806.08295 — choose seed count by power analysis (t-test, bootstrap CI).
- Bouthillier et al. 2021, "Accounting for Variance in Machine Learning Benchmarks", MLSys 2021, https://arxiv.org/abs/2103.03098 — randomise all variance sources (data order, init, hyperparameters), not just one.
- Agarwal, Schwarzer, Castro, Courville & Bellemare 2021, "Deep Reinforcement Learning at the Edge of the Statistical Precipice", NeurIPS 2021, https://arxiv.org/abs/2108.13264 — point estimates from few runs are unreliable; report stratified bootstrap CIs, IQM, probability of improvement (library `rliable`).

**Assessment.** With eval_n = 1000 the per-seed binomial SE is ≤ 0.016, so evaluation noise is small; seed-to-seed training variance dominates and 3 seeds cannot estimate it. A bootstrap over 3 values has only 10 distinct resamples, so CIs are degenerate. "Within 0.05" on means is a point-estimate comparison: it can pass with a true deficit and fail with none. It is really a **non-inferiority** question and should be tested as one (one-sided CI on the paired difference; TOST equivalence testing, Schuirmann 1987 — classical, **citation not re-checked**). The geometry preregistration is frozen; do not change its gates retroactively, but report the CI analysis alongside them.

**Verdict:** NEEDS FIX.
**Fix (minimum):** ≥ 5 seeds for any exploratory/descriptive statement; ≥ 10 seeds for any gate that decides canon (rev13) or a hypothesis verdict, or a power analysis per Colas et al. using the observed seed SD. Pair runs by seed (same data stream and init seed across models where architecture allows). Gate on the 95% bootstrap CI of the paired difference: non-inferiority passes if the lower bound > −0.05; "lowers accuracy by ≥ 0.50" passes if the CI's upper bound of (intervened − unmodified) < −0.50. Report every per-seed value, mean, IQM and CI.

## 7. Laplacian for complex, directed coupling

**What we do.** Hypothesis doc: "the fabric's coupling C is complex and non-symmetric, so the plain Laplacian does not apply. Use the Laplacian of |C|+|C|ᵀ for the topology alone, or a magnetic (Hermitian) Laplacian, which keeps the phase of the coupling."

**Literature.**
- Fanuel, Alaíz, Fernández & Suykens 2018, "Magnetic eigenmaps for the visualization of directed graphs", *Appl. Comput. Harmon. Anal.* 44(1), 189–199, https://doi.org/10.1016/j.acha.2017.01.004 (https://arxiv.org/abs/1606.08266). Definition (as implemented in NetworkX, https://networkx.org/documentation/latest/reference/generated/networkx.linalg.laplacianmatrix.magnetic_laplacian_matrix.html): W' = (W+Wᵀ)/2, H^(q)_jk = W'_jk e^{2πi q δ_jk} with δ_jk ∈ {+1, −1, 0} encoding edge direction, L^(q) = D − H^(q), 0 ≤ q ≤ 0.5.
- Hermitian adjacency of digraphs: Guo & Mohar 2017 and Liu & Li 2015 — seen only as citations in secondary sources (**unconfirmed**).
- Connection Laplacian (Laplacian with a unitary phase on each edge): Singer & Wu 2012, "Vector diffusion maps and the connection Laplacian", *Comm. Pure Appl. Math.* 65(8), https://doi.org/10.1002/cpa.21395 (https://arxiv.org/abs/1102.0075).
- Connectome harmonics (the symmetric case): Atasoy, Donnelly & Pearson 2016, *Nat. Commun.* 7, 10340, https://doi.org/10.1038/ncomms10340.

**Assessment.**
1. "|C|+|C|ᵀ for topology" is correct (any positive scale gives the same eigenvectors).
2. **The magnetic Laplacian does not keep the coupling's phase.** It starts from a real directed adjacency and turns *direction* (asymmetry of presence) into a phase via a free charge q. Applied to |C| it encodes which way edges point, and discards arg C_ij.
3. **To keep the phase,** use the Hermitian part H = (C + C^†)/2 with zero diagonal, D_ii = Σ_j |H_ij|, L_H = D − H. This is a U(1) connection Laplacian (Singer & Wu's framework with 1×1 unitary edge maps); it is Hermitian PSD, since x^†L_H x = ½ Σ_ij |H_ij| |x_i − e^{i arg H_ij} x_j|² ≥ 0 (my derivation). Its low modes are phase-consistent collective patterns; λ_min > 0 measures phase frustration around cycles. H is also the part of C that governs activity growth: the coupling's contribution to d/dt Σ|z_i|² is z^†(C + C^†)z = 2 z^†Hz (my derivation).
4. **What every Hermitian construction loses:** the anti-Hermitian part (C − C^†)/2 generates rotation/transport, and C is non-normal (transient amplification). The model's coupling is additive (ż_i ∋ Σ_j C_ij z_j), not diffusive (Σ_j C_ij (z_j − z_i)), so Laplacian modes are not the dynamics' modes. Dynamical modes are eigenvectors of the Jacobian diag(μ + iω − 2β|z|²…) + C at an operating point, or DMD modes (item 4). Structural modes from L_H describe the possible; only the Jacobian/DMD describes what the dynamics do.

**Verdict:** NEEDS FIX (wording and choice of operator).
**Fix:** see Corrections.

---

## Corrections to apply

**`emergent-relational-fabric-hypothesis.md`**
1. Line 44 (Structural space, "Correction"): replace "or a magnetic (Hermitian) Laplacian, which keeps the phase of the coupling" with: "or, to keep the phase of the coupling, the connection Laplacian of its Hermitian part, $L_H=D-H$ with $H=(C+C^\dagger)/2$ (zero diagonal), $D_{ii}=\sum_j|H_{ij}|$ (Singer & Wu 2012). The magnetic Laplacian (Fanuel et al. 2018) encodes edge *direction* as a phase and discards $\arg C_{ij}$. All Hermitian operators drop the anti-Hermitian (rotational) part of $C$; dynamical modes come from the Jacobian or DMD, not from a Laplacian."
2. Line 22 (caution 2): replace "against size-matched random perturbations" with "using in-distribution (interchange/resample) interventions with a stated predicted output, against ≥ 20 control perturbations matched in norm and in variance explained under the state distribution".
3. Line 46 (autonomy test): add baselines persistence, input-only, PCA and DMD projections; score as held-out skill over persistence at horizons 1, 5, 20 with matched predictor class; add "the gain from adding $Z_t$ to $(q_t,u_t)$ is the operational dynamical dependence (Barnett & Seth 2023)".

**`unified-computational-architecture-rev12.5.md`**
4. Section 17 (Dynamics): replace "amplitude-weighted coherence; … effective dimensionality and synchronization collapse" with "order parameter r(t) (amplitude-weighted and unweighted) over a window, its time variance, mean pairwise PLV and PLV top-eigenvalue fraction; effective dimensionality (final-state, trajectory, phase-aligned, normalised); synchronization collapse = high PLV and low trajectory PR".
5. Section 18 row "randomly rewire matched edges": "rewire under the null ladder N1–N4 (diagonal fixed; row-wise; degree-preserving swaps; reciprocal pairs), ≥ 10 rewire seeds, readout edges frozen, stability logged, against a norm-matched non-topological perturbation; acute and retrained".
6. Section 16.2 / 17: replace "uncertainty interval over seeds" with "95% stratified bootstrap CI over ≥ 10 paired seeds (≥ 5 for descriptive results); report per-seed values, mean and IQM".

**`osc/osc/models_full.py`**
7. `diagnostics(re, im, hr=None, hi=None)`: keep `eff_dim` but rename the key to `eff_dim_final`; add `eff_dim_norm` (/2N), `eff_dim_aligned` (states rotated by `exp(-1j*angle(z.sum(1)))` first), and, when the history is passed, `eff_dim_traj`, `coh_mean`, `coh_var`, `coh_unweighted`, `plv_mean`, `plv_top_frac`, plus `coh_null = 1/sqrt(N)`. Callers pass `hr[-W:], hi[-W:]`.
8. `rewire(m, seed=0, mode="offdiag")`: implement modes `offdiag` (diagonal fixed), `row` (within-row off-diagonal permutation), `degree` (Maslov–Sneppen swaps on the top-k active graph, complex weight travels with the edge), keeping the old `all` mode only for back-compatibility; store `m.rewire_spectral_abscissa = (before, after)`; for `OscFull` with edge readouts, cache `edges()` indices before rewiring and use the cached indices in `features()`.
9. Add `perturb_matched(m, seed, ref)`: adds complex Gaussian noise to C with the same Frobenius-norm change as a reference rewire, as the non-topological control.

**`osc/experiments/` (next preregistration, not the frozen geometry one)**
10. Seeds ≥ 10 for gates; gates as CI bounds on paired differences (non-inferiority: lower bound of 95% bootstrap CI of R − Cf > −0.05; effect: upper bound of intervened − unmodified < −0.50). For the frozen `preregistration_geometry.json`, keep its gates as written and add the CI analysis to the report as a supplement, labelled post hoc.
11. In `dryrun_fabric.py`, evaluate each rewire mode over ≥ 10 seeds and log the matched-perturbation control next to `acc_rewire`.
