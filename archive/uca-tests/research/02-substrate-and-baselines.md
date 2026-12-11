# 02 — Substrate and baselines: what the literature already says

Date: 2026-12-09. Scope: rev13 (`unified-computational-architecture-rev13.md`), `osc/osc/models.py`, `osc/osc/controls.py`.
Legend: **[V]** verified against the primary source in this pass (abstract, full text or official code); **[S]** confirmed only via secondary source or partial text; **[U]** from memory, not re-checked in this pass. Treat [U] as needing a check before it goes in a paper.

## Bottom line

1. "A near-unit-modulus linear (complex) recurrence holds a symbol across long blank delays where a default-initialized GRU/LSTM fails" is textbook since 2015–2016 (IRNN, uRNN, orthogonal RNNs), and it is the design principle of S4/S4D/LRU. H2a as "geometric state beats conventional memory on delayed recall" is not novel, and against a properly configured LRU it is unlikely to hold at all.
2. Our GRU baseline is the known-weak configuration (default PyTorch init, no chrono/forget-bias init). The literature has a one-line fix (chrono init) that removes most of the gated-RNN deficit on copy tasks.
3. Our oscillator uses forward Euler. Forward Euler on a rotation is expansive (|1 + iωΔt| > 1), so in the current code ω ≠ 0 also injects growth that the cubic term must absorb. Any ω-sweep (H2b) run on this integrator confounds rotation with amplitude growth. This needs fixing before H2b is tested.
4. Delayed recall of one symbol is the wrong task for H2b. Tasks where frequency is known to matter: continuous-signal delay / reconstruction (Fourier-type memory), frequency discrimination, interval timing, and binding by synchrony.

## Q1. Oscillator, complex, unitary and identity RNNs: claims about long memory and why

| Work | Mechanism | Memory claim and stated reason |
|---|---|---|
| Le, Jaitly, Hinton 2015, IRNN [1] [U-details] | ReLU RNN, W_hh = I, zero bias | Identity init makes the recurrent Jacobian ≈ I at start, so gradients neither vanish nor explode early; solves adding problem to T≈400 and pixel MNIST. Note: Arjovsky et al. [2] report the IRNN never beat the adding baseline in their runs and was unstable on copy [V]. IRNN results are tuning-sensitive. |
| Arjovsky, Shah, Bengio 2016, uRNN [2] [V] | unitary W, eigenvalues of modulus exactly 1 | Norm-preserving recurrence bounds ‖∂C/∂h_t‖ ≤ ‖∂C/∂h_T‖; gradient norm does not decay at init. Solves copy to T=500; LSTM beat the memoryless baseline only at T=100. |
| Henaff, Szlam, LeCun 2016 [3] [S] | orthogonal / identity init | Builds explicit RNN solutions for copy/adding; init (random orthogonal or identity) is "critical for success" on long-memory tasks. |
| Wisdom et al. 2016 full-capacity uRNN [4]; Helfrich et al. 2018 scoRNN [5]; Lezcano-Casado & Martínez-Rubio 2019 expRNN [6] [U] | orthogonality *maintained during training* | Same argument; better copy results than uRNN. Our "ORNN" is only orthogonal-*initialized*, which is weaker. |
| Wolter & Yao 2018, complex gated RNN [7] [V-abstract] | complex, norm-preserving transitions + gates | Stable convergence and competitive results on synthetic memory and adding tasks. Directly a "complex-state recurrent" baseline. |
| Chang et al. 2019, AntisymmetricRNN [8] [S] | ODE view, antisymmetric W (imaginary eigenvalues) | Continuous system is neutrally stable; forward Euler of it is not, so they subtract a diffusion term γI. Directly relevant to our Euler integrator. |
| Rusch & Mishra 2021, coRNN [9] [V-abstract] | time-discretized 2nd-order ODE of coupled, damped, forced nonlinear oscillators (IMEX) | Proven bounds on hidden-state gradients mitigate exploding/vanishing gradients; adding problem at very long T, sMNIST/psMNIST. ICLR 2021 oral. |
| Rusch & Mishra 2021, UnICORNN [10] [V-abstract] | structure-preserving (symplectic) discretization of a Hamiltonian oscillator system | Time-reversible, invertible, memory-efficient; gradient bounds; "very long time dependencies". ICML 2021 (PMLR 139). |
| Rusch & Rus 2025, LinOSS [11] [V-abstract] | linear forced harmonic oscillators as an SSM; implicit and IMEX discretizations | Stability needs only a nonnegative diagonal state matrix; IMEX version conserves time-reversibility; universal approximator of causal operators; ~2× better than Mamba/LRU on a 50k-length task. Follow-up D-LinOSS learns dissipation [12]. |
| Miyato et al. 2025, AKOrN [13] [V] | generalized Kuramoto units on the unit hypersphere ("all the information is encoded in their directions"), natural-frequency term Ω | Not a sequence-memory paper. Targets binding (object discovery), robustness, calibration, Sudoku reasoning. Ω-ablation (App. D.3.2): Ω helps OOD Sudoku with energy voting (51.7→74.0/81.6 vs 49.6→46.8 without Ω); authors: Ω "prevents the oscillators from being stuck in bad minima". |
| Stuart–Landau / Hopf networks: Biswas, Pallikkulath, Chakravarthy 2021 [14] [S]; DONN 2024 [15] [S]; SL graph NN 2025 [16] [S] | supercritical Hopf / SL units, complex coupling | Signal storage/reconstruction (EEG), classification, graph learning. None claims an advantage over modern gated/SSM baselines on long-delay recall. |
| Effenberger, Carvalho, Dubinin, Singer 2025, HORN [17] [S] | damped harmonic oscillator RNN | Oscillating nodes outperform non-oscillating architectures on pattern recognition (sMNIST etc.). Closest prior claim to "oscillation helps" in RNNs. |
| Keller, Muller, Sejnowski, Welling 2024, Wave-RNN [18] [V] | shift-initialized (permutation, hence orthogonal) convolutional recurrence producing traveling waves | Wave models learn faster and reach lower error than wave-free RNNs on copy (T up to 480) and adding (T up to 1000); baselines were iRNN, not GRU/LSTM. |

Common thread: every one of these attributes long memory to **near-unit-modulus (marginally stable) linearized dynamics plus a discretization that keeps it so**. Oscillation per se is not the stated reason in coRNN/UnICORNN/LinOSS; it is the vehicle that makes an energy-conserving or bounded-gradient system easy to write down.

## Q2. LRU: paper vs. `controls.py`

Source: Orvieto et al. 2023 [19], Appendix A code, verified in full text [V].

Paper:
- `nu_log = log(-0.5*log(u1*(r_max²-r_min²)+r_min²))`, `theta_log = log(max_phase*u2)`, λ = exp(−exp(nu_log) + i·exp(theta_log)).
- Code defaults `r_min=0, r_max=1, max_phase=6.28`. Small phase `[0, π/10]` was introduced for PathX only ("We did not explore using a smaller phase at initialization for the other LRA tasks"). r_min/r_max were swept per task (e.g. 0.9–0.999 range used for long tasks).
- `gamma_log = log(sqrt(1−|λ|²))`, a **trainable** parameter initialized at that value; B_norm = B·exp(gamma_log). Footnote 9: recomputing γ = sqrt(1−|λ|²) every iteration "work[s] similarly in practice".
- B_re, B_im ~ N(0,1)/sqrt(2H); C_re, C_im ~ N(0,1)/sqrt(N); D ~ N(0,1); y = Re(Cx) + D⊙u.
- The LRU is a *layer* inside a 6-layer residual stack with layer/batch norm and position-wise MLP/GLU; AdamW with smaller LR and no weight decay on recurrent parameters.

`controls.py` LRU matches: nu parameterization (exact), stable exponential magnitude, B init scale, ring init.
Discrepancies:

| # | `controls.py` | Paper | Impact |
|---|---|---|---|
| 1 | single linear recurrent layer + linear readout, no MLP/GLU, no norm, no residual, no depth | 6-layer residual block architecture with nonlinear MLP/GLU | Fine for recalling one symbol (linear readout suffices). Unfair for H7 (transformation) or any nonlinear task: a lone linear LRU cannot compute nonlinear functions of its history. Call it "LRU cell" in reports. |
| 2 | γ recomputed from |λ| each forward | trainable γ (init same value) | Paper says tied γ works similarly. Low impact; note it. |
| 3 | `theta` raw (phase can go negative) | log-parameterized phase (stays positive) | Negligible. |
| 4 | no D·u skip | D·u skip | Negligible for delayed recall. |
| 5 | r ∈ [0.9, 0.999], max_phase π/10 as defaults | defaults [0, 1], 2π; these values are task-tuned | Legitimate tuned choice, favourable to long memory. But it makes the LRU itself a near-ω=0 model (phase ≤ 0.31 rad/step), so "LRU vs R" is nearly a like-for-like comparison of two neutral complex memories. |
| 6 | optimizer settings unknown here | smaller LR, no weight decay on ν, θ, γ | Check the training script; apply the same rule to μ, ω, β, C of the oscillators. |
| 7 | rev13 §5 says "|λ| ∈ [0.9, 0.999]" | that is the init ring, not a constraint | Wording fix (λ can move during training, staying < 1). |

S4/S4D/Mamba on copy-type tasks:
- S4 [20] and S4D [21] are LTI and solve long-range fixed-position memory easily (LRA, sequential tasks). S4D ablation: S4D-Real (real-only spectrum) is worse than complex S4D-Inv/Lin on the ablation datasets [S: table text garbled in extraction; direction confirmed, exact numbers not]; S4D authors: imaginary parts "control the oscillating frequencies of the basis function. Critically, these should be spread out" [V].
- Mamba [22] [V-abstract, details U]: LTI SSMs lack "content-based reasoning"; paper's Selective Copying and Induction Heads tasks show S4-type LTI models fail when the *position* of the item to recall varies, selective (input-dependent) models succeed.
- Jelassi et al. 2024 [23] [U]: fixed-state models (SSMs) are worse than Transformers at copying long strings; capacity bound by state size.
Implication: delayed recall of one symbol at a fixed or cued position is the *easy* case for any LTI memory. It does not separate geometric from linear-diagonal memory.

## Q3. Gated RNNs on long blank delays; standard protocols

- **Copy task** (Arjovsky et al. 2016 [2], [V]): alphabet 10; first 10 symbols drawn from 8 data symbols; T−1 blanks; one delimiter; 10 more blanks; target is blanks then the 10 symbols. Loss: mean cross-entropy over all steps; memoryless baseline 10·log 8 / (T+20). T ∈ {100, 200, 300, 500}; ~6.5k params per model. LSTM beats baseline only at T=100.
- **Adding task** ([2] [V]; originally Hochreiter & Schmidhuber 1997 [24] [U]): two length-T channels, U[0,1] values and a marker with one 1 in each half; target = sum of marked values; baseline MSE 0.167 (predict 1). LSTM and uRNN beat baseline to T=400.
- **Gated failure is largely an initialization artifact.** Tallec & Ollivier 2018 [25] [S]: chrono init of LSTM/GRU gate biases, b_f ~ log U[1, T_max−1], b_i = −b_f, "largely outperforms" standard init on copy (T=500, 2000) and avoids the memoryless plateau; speeds up adding. Jozefowicz et al. 2015 [26] [U]: forget-gate bias 1 closes much of the LSTM gap. Orhan & Pitkow 2020 [27] [S]: LSTM and tanh RNN could not be trained on copy-500 or addition-750.
- Training budget: uRNN/IRNN papers stress "very few iterations" for unitary models vs. thousands for LSTM [2]. A 300–400-step budget favours models whose init already sits at the memory solution (identity, orthogonal, neutral complex), and penalizes default-init gated models. That is a known bias, not a finding.

Our task (one symbol, 60–120 blanks, recall at query) is a 1-symbol copy task at T≈60–120 plus a query cue. It is easier than copy-T (one item, short T). The GRU failing at 300–400 steps is consistent with the literature for default init and short budgets.

## Q4. Is "neutral complex diagonal memory beats gated RNNs on long recall" known? What is left for H2a/H2b?

Yes, known. The uRNN/orthogonal line (2016), IRNN (2015), and the SSM/LRU line (2021–2023) all rest on it; LRU explicitly: "to learn long-range dependencies and avoid quickly vanishing gradients, eigenvalues in the recurrence need to have magnitude close to 1" [19, V]. LRU Thm 3.1 also shows a dense linear RNN is equivalent (in spectrum) to a complex diagonal one [V], so our dense complex coupling C does not escape this family.

What could still be new:
- **H2a, narrowed:** the *nonlinear* SL term (β|z|²z) and unit-modulus states (model N) give something an LRU cannot, e.g. robustness to input noise/distractors during the delay, length extrapolation beyond trained delays, or multi-item storage in attractor states. That needs tasks where linear memory degrades (distractor tokens during the delay, noise, delays longer than training). Prior art to beat: LRU, chrono-GRU, expRNN, coRNN/LinOSS.
- **Mechanism claim:** with μ=0, β=1 and C's circular-law radius ≈ 0.7 (entries N(0, g²) re and im, g = 0.5/√N), the linearization at z=0 has eigenvalues with positive real part; the cubic term then saturates. Memory in models C–F may be **attractor memory** (input-selected fixed points / limit cycles), not "neutral, slowly decaying" memory as rev13 §0 states. Unverified; check before claiming the mechanism (fixed-point analysis à la Sussillo & Barak 2013 [28] [U]).
- **H3 (relational readout invariance)** and the rotation-invariant Q_ij readout are closer to the complex-autoencoder/synchrony literature (Reichert & Serre 2014 [29] [U]; Löwe et al. 2022 [30] [U]; AKOrN [13]) than to RNN memory; novelty depends on that literature, not this one.
- **H2b** is open in a narrow sense: no paper we found isolates learnable ω vs ω=0 inside an otherwise identical nonlinear complex RNN on memory tasks. Related evidence: AKOrN Ω-ablation helps reasoning [13, V]; S4D real-only spectrum underperforms complex [21, S]; LRU finds *small* phase is better for PathX than large phase [19, V], i.e. too much rotation hurts very long memory.

## Q5. Where rotation/nonzero frequency is known or likely to help; fair H2b tasks

Evidence:
- Fourier/Legendre memory: S4D-Lin's basis is damped Fourier functions; imaginary parts must be spread out [21, V]. HiPPO [31] [U] and Legendre Memory Units [32] [U] show that representing a sliding window of a *continuous* signal needs oscillatory (complex) modes; a real decaying basis represents it poorly.
- Phased LSTM [33] [S]: oscillatory time gate; faster convergence on long sequences; tailored sinusoid-frequency classification task.
- AKOrN [13] [V]: Ω (rotation) improves Sudoku OOD with energy voting.
- HORN [17] [S] and Wave-RNN [18] [V]: oscillation/waves beat matched non-oscillating RNNs, but against weak baselines (no LRU/chrono-GRU).

Fair H2b tasks (rotation should matter; all baselines get the same steps and budget):
1. **Delayed continuous-signal reconstruction** (LMU-style "delay task": output u(t−τ) for a band-limited random signal; or reconstruct a window). Prediction if rotation helps: ω-sweep arms beat R at matched size.
2. **Frequency discrimination / classification of sinusoids**, including sparse/irregular sampling (Phased LSTM task).
3. **Interval timing without a cue**: output a symbol exactly K steps after a start cue, K varied, no query token. Rotation acts as a clock; R must build one from C.
4. **Phase-coded binding**: e.g. two attribute streams presented with a shared rhythm; recall which attribute went with which object. Binding-by-synchrony literature [13, 29, 30].
5. **Long-delay recall with length extrapolation** (train T ≤ 120, test T ∈ {240, 480}) as a negative control: rotation should *not* help; if it hurts, that matches LRU's small-phase finding.

## What this means for rev13

- **Already known:** neutral near-unit-modulus memory beats default gated RNNs on blank-delay recall (H2a as currently worded). Identity/orthogonal/complex-diagonal baselines solving it is expected. GRU failing at short budgets with default init is expected.
- **Probably false as worded:** "best geometric model beats the best conventional baseline (incl. LRU)" on plain delayed recall. LRU with ring init 0.9–0.999 is the reference solution to this task; expect a tie at ceiling. Time-to-threshold is the only axis left, and it is init-dominated.
- **Open:** (a) whether the SL nonlinearity / unit-modulus constraint buys robustness, extrapolation or capacity over LRU; (b) whether memory in C–F is attractor-based rather than neutral; (c) H2b on tasks where frequency is the signal; (d) H3, judged against the synchrony/complex-autoencoder literature.
- **Name policy is right**: the evidence so far supports "complex-state recurrent", not "oscillatory".

## Corrections to apply

To rev13:
1. §0 table, row 3: replace "neutral (slowly decaying) geometric memory is the candidate mechanism" with "near-unit-modulus or attractor memory in a complex state (mechanism to be determined by fixed-point analysis)". Cite [2], [19].
2. §4 H2a: reword to "geometric model matches the best conventional baseline on delayed recall and beats it on at least one of: distractor-filled delay, delay length extrapolation, multi-item capacity". State that plain delayed recall is a sanity check, not evidence for H2a.
3. §4 H2b: require tasks from Q5 (at least 1, 2 or 3), not delayed recall. Add: "ω-sweep uses an exact-rotation (exponential) or IMEX integrator so ω changes phase only."
4. §5 standing controls: change "LRU (complex diagonal, |λ| ∈ [0.9, 0.999])" to "LRU cell (single linear layer; ring init |λ| ∈ [0.9, 0.999], phase ∈ [0, π/10]; γ tied to |λ|)". Add **GRU with chrono init** (and optionally LSTM, forget-bias 1). Rename ORNN to "orthogonal-init tanh RNN"; optionally add expRNN as the constrained orthogonal baseline. Consider coRNN or LinOSS as the oscillator-RNN prior-art baseline for any "oscillatory" claim.
5. §2: note that forward Euler with ω ≠ 0 multiplies |z| by sqrt(1+ω²Δt²) per substep (ω=3, Δt=0.1: ×1.044; over 240 substeps ≈ ×3·10⁴ before the cubic term), so the R vs ω≠0 comparison is currently confounded.
6. Add a related-work line: IRNN [1], uRNN [2], LRU [19], coRNN/UnICORNN/LinOSS [9–11], AKOrN [13], Wave-RNN [18], chrono init [25].

To `controls.py` / `models.py` (do not edit here; proposed):
1. Integrator: apply rotation exactly, `z ← e^{iωΔt}·z` (rotate re, im by angle ωΔt), then Euler for the remaining terms; or use the IMEX scheme of coRNN/LinOSS. Same change in `OscNorm.rollout`.
2. GRU baseline (`models.GRUModel`): add a chrono-init variant: `bias_hh` update-gate slice set so the gate keeps state, e.g. for PyTorch GRU (gate order r, z, n) set z-gate bias = log U[1, T_max−1] with T_max ≈ 1.5 × max delay (PyTorch's z multiplies h_{t−1}, so positive bias = remember). Verify the sign against PyTorch docs.
3. LRU: either make γ trainable (`gamma_log` parameter initialized at log sqrt(1−|λ|²)) to match the paper, or document the tied variant (footnote 9 [19]). Add optional D·u skip. For H7, add an "LRU block" (LRU → GLU/MLP → residual, LayerNorm) so the baseline can do nonlinear transforms.
4. Optimizer: no weight decay and lower LR on recurrent-dynamics parameters (LRU ν, θ, γ; oscillator μ, ω, β) for all models alike [19].
5. Diagnostics: log, for the blank period, ‖z_{t+1} − z_t‖ and the Jacobian spectrum at the final state, to classify memory as neutral vs attractor.
6. Report the gradient-clipping setting for every model (IRNN results depend on it [1, 2]).

## References

1. Q. V. Le, N. Jaitly, G. E. Hinton. "A Simple Way to Initialize Recurrent Networks of Rectified Linear Units." arXiv:1504.00941, 2015. https://arxiv.org/abs/1504.00941 [U]
2. M. Arjovsky, A. Shah, Y. Bengio. "Unitary Evolution Recurrent Neural Networks." ICML 2016. arXiv:1511.06464. https://arxiv.org/abs/1511.06464 [V]
3. M. Henaff, A. Szlam, Y. LeCun. "Recurrent Orthogonal Networks and Long-Memory Tasks." ICML 2016, PMLR 48:2034–2042. https://proceedings.mlr.press/v48/henaff16.html ; arXiv:1602.06662 [S]
4. S. Wisdom, T. Powers, J. Hershey, J. Le Roux, L. Atlas. "Full-Capacity Unitary Recurrent Neural Networks." NeurIPS 2016. arXiv:1611.00035. https://arxiv.org/abs/1611.00035 [U]
5. K. Helfrich, D. Willmott, Q. Ye. "Orthogonal Recurrent Neural Networks with Scaled Cayley Transform." ICML 2018. arXiv:1707.09520. https://arxiv.org/abs/1707.09520 [U]
6. M. Lezcano-Casado, D. Martínez-Rubio. "Cheap Orthogonal Constraints in Neural Networks: A Simple Parametrization of the Orthogonal and Unitary Group." ICML 2019. arXiv:1901.08428. https://arxiv.org/abs/1901.08428 [U]
7. M. Wolter, A. Yao. "Complex Gated Recurrent Neural Networks." arXiv:1806.08267, 2018 (NeurIPS 2018 per our recollection; venue not on arXiv page). https://arxiv.org/abs/1806.08267 [V-abstract, venue U]
8. B. Chang, M. Chen, E. Haber, E. H. Chi. "AntisymmetricRNN: A Dynamical System View on Recurrent Neural Networks." ICLR 2019. arXiv:1902.09689. https://arxiv.org/abs/1902.09689 [S]
9. T. K. Rusch, S. Mishra. "Coupled Oscillatory Recurrent Neural Network (coRNN): An accurate and (gradient) stable architecture for learning long time dependencies." ICLR 2021 (oral). arXiv:2010.00951. https://arxiv.org/abs/2010.00951 ; https://iclr.cc/virtual/2021/oral/3381 [V]
10. T. K. Rusch, S. Mishra. "UnICORNN: A recurrent model for learning very long time dependencies." ICML 2021, PMLR 139:9168–9178. arXiv:2103.05487. https://arxiv.org/abs/2103.05487 [V]
11. T. K. Rusch, D. Rus. "Oscillatory State-Space Models." ICLR 2025 (oral). arXiv:2410.03943. https://arxiv.org/abs/2410.03943 [V]
12. J. Boyer, T. K. Rusch, D. Rus. "Learning to Dissipate Energy in Oscillatory State-Space Models." arXiv:2505.12171, 2025. https://arxiv.org/abs/2505.12171 [S]
13. T. Miyato, S. Löwe, A. Geiger, M. Welling. "Artificial Kuramoto Oscillatory Neurons." ICLR 2025 (oral). arXiv:2410.13821. https://arxiv.org/abs/2410.13821 [V]
14. D. Biswas, S. Pallikkulath, V. S. Chakravarthy. "A Complex-Valued Oscillatory Neural Network for Storage and Retrieval of Multidimensional Aperiodic Signals." Front. Comput. Neurosci. 15:551111, 2021. https://www.frontiersin.org/articles/10.3389/fncom.2021.551111/full [S; title from memory U]
15. "Deep Oscillatory Neural Network" (DONN). arXiv:2405.03725, 2024. https://arxiv.org/abs/2405.03725 [S; author list not verified]
16. "Stuart-Landau Oscillatory Graph Neural Network." arXiv:2511.08094, 2025. https://arxiv.org/abs/2511.08094 [S; authors not verified]
17. F. Effenberger, P. Carvalho, I. Dubinin, W. Singer. "The functional role of oscillatory dynamics in neocortical circuits: A computational perspective." PNAS 122(4):e2412830122, 2025. https://doi.org/10.1073/pnas.2412830122 [S]
18. T. A. Keller, L. Muller, T. Sejnowski, M. Welling. "Traveling Waves Encode the Recent Past and Enhance Sequence Learning." ICLR 2024. arXiv:2309.08045. https://arxiv.org/abs/2309.08045 [V]
19. A. Orvieto, S. L. Smith, A. Gu, A. Fernando, C. Gulcehre, R. Pascanu, S. De. "Resurrecting Recurrent Neural Networks for Long Sequences." ICML 2023. arXiv:2303.06349. https://arxiv.org/abs/2303.06349 [V full text; venue U]
20. A. Gu, K. Goel, C. Ré. "Efficiently Modeling Long Sequences with Structured State Spaces." ICLR 2022. arXiv:2111.00396. https://arxiv.org/abs/2111.00396 [U]
21. A. Gu, A. Gupta, K. Goel, C. Ré. "On the Parameterization and Initialization of Diagonal State Space Models." arXiv:2206.11893 (NeurIPS 2022, venue U). https://arxiv.org/abs/2206.11893 [V text; table numbers S]
22. A. Gu, T. Dao. "Mamba: Linear-Time Sequence Modeling with Selective State Spaces." arXiv:2312.00752, 2023. https://arxiv.org/abs/2312.00752 [V-abstract; task details U]
23. S. Jelassi, D. Brandfonbrener, S. M. Kakade, E. Malach. "Repeat After Me: Transformers are Better than State Space Models at Copying." ICML 2024. arXiv:2402.01032. https://arxiv.org/abs/2402.01032 [U]
24. S. Hochreiter, J. Schmidhuber. "Long Short-Term Memory." Neural Computation 9(8):1735–1780, 1997. https://doi.org/10.1162/neco.1997.9.8.1735 [U]
25. C. Tallec, Y. Ollivier. "Can recurrent neural networks warp time?" ICLR 2018. arXiv:1804.11188. https://arxiv.org/abs/1804.11188 [S]
26. R. Jozefowicz, W. Zaremba, I. Sutskever. "An Empirical Exploration of Recurrent Network Architectures." ICML 2015. https://proceedings.mlr.press/v37/jozefowicz15.html [U]
27. A. E. Orhan, X. Pitkow. "Improved memory in recurrent neural networks with sequential non-normal dynamics." ICLR 2020. arXiv:1905.13715. https://arxiv.org/abs/1905.13715 [S]
28. D. Sussillo, O. Barak. "Opening the Black Box: Low-Dimensional Dynamics in High-Dimensional Recurrent Neural Networks." Neural Computation 25(3):626–649, 2013. https://doi.org/10.1162/NECO_a_00409 [U]
29. D. P. Reichert, T. Serre. "Neuronal Synchrony in Complex-Valued Deep Networks." ICLR 2014. arXiv:1312.6115. https://arxiv.org/abs/1312.6115 [U]
30. S. Löwe, P. Lippe, M. Rudolph, M. Welling. "Complex-Valued Autoencoders for Object Discovery." TMLR 2022. arXiv:2204.02075. https://arxiv.org/abs/2204.02075 [U]
31. A. Gu, T. Dao, S. Ermon, A. Rudra, C. Ré. "HiPPO: Recurrent Memory with Optimal Polynomial Projections." NeurIPS 2020. arXiv:2008.07669. https://arxiv.org/abs/2008.07669 [U; NeurIPS 2020 venue confirmed in S4D reference list]
32. A. Voelker, I. Kajić, C. Eliasmith. "Legendre Memory Units: Continuous-Time Representation in Recurrent Neural Networks." NeurIPS 2019. https://papers.nips.cc/paper/2019/hash/952285b9b7e7a1be5aa7849f32ffff05-Abstract.html [U; URL hash unverified, search title]
33. D. Neil, M. Pfeiffer, S.-C. Liu. "Phased LSTM: Accelerating Recurrent Network Training for Long or Event-based Sequences." NeurIPS 2016, pp. 3882–3890. arXiv:1610.09513. https://arxiv.org/abs/1610.09513 [S]
34. L. Jing, C. Gulcehre, J. Peurifoy, Y. Shen, M. Tegmark, M. Soljačić, Y. Bengio. "Gated Orthogonal Recurrent Units: On Learning to Forget." Neural Computation 31(4), 2019. arXiv:1706.02761. https://arxiv.org/abs/1706.02761 [S; claims GORU beats GRU/LSTM on copying among others; GRU-specific numbers not checked]
