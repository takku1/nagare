# Measuring brain activity and analysing it

## Recording methods

| Method | Measures | Spatial res. | Temporal res. | Coverage | Invasive |
|---|---|---|---|---|---|
| patch clamp | single-cell membrane potential, currents | sub-cellular | µs | 1–few cells | yes |
| extracellular electrodes / Neuropixels | spikes (single units), LFP | ~10–50 µm | ms | hundreds–thousands of neurons per probe | yes |
| ECoG / sEEG | cortical field potentials | mm | ms | regions | yes (clinical) |
| calcium imaging (2-photon, light-sheet) | Ca²⁺ fluorescence as a proxy for spiking | cellular | ~10–100 ms (indicator kinetics) | thousands–100,000+ neurons | yes (animals) |
| voltage imaging | membrane potential | cellular | ms | fewer cells | yes |
| EEG | scalp potentials from synchronized pyramidal dendrites | cm | ms | whole head | no |
| MEG | magnetic fields of intracellular currents | ~mm–cm | ms | whole head | no |
| fMRI (BOLD) | blood oxygenation via neurovascular coupling | ~1–3 mm (sub-mm at 7T) | ~1–2 s sampling, ~5 s response | whole brain | no |
| PET | metabolism, receptor density | ~4–5 mm | minutes | whole brain | tracer |
| fNIRS | cortical hemodynamics | cm | ~0.1 s | superficial cortex | no |
| diffusion MRI | white-matter microstructure, tractography | mm | static | whole brain | no |
| electron microscopy connectomics | every synapse | nm | static | mm³ | post-mortem |

**Perturbation methods:** lesions, pharmacology, electrical microstimulation, TMS and tDCS (humans), optogenetics and chemogenetics (DREADDs) for cell-type-specific causal control in animals.

## The signals and their sources

- **LFP / EEG** mostly reflect synchronized synaptic currents in aligned pyramidal dendrites, not spikes; >10,000s of synchronously active neurons are needed for scalp EEG.
- **BOLD** reflects synaptic input and local processing more than output spiking (Logothetis et al. 2001); hemodynamic response function (canonical double gamma) peaks ~5 s.
- **Calcium** signals are a low-pass filtered, nonlinear function of spiking; deconvolution (e.g. OASIS, MLspike, CASCADE) estimates spikes.

## Spike-train analysis

- Peri-stimulus time histogram (PSTH), tuning curves, spike-triggered average (reverse correlation): STA $=\frac1N\sum_ns(t_n-\tau)$.
- Inter-spike interval distributions, Fano factor $F=\operatorname{Var}(N)/\mathbb E(N)$ (≈1 for Poisson), coefficient of variation.
- Cross-correlograms for putative monosynaptic connections; noise correlations.
- Spike sorting (Kilosort, MountainSort).

## Spectral analysis

- **Power spectrum** by Welch's method or multitaper (Thomson 1982).
- **Time–frequency:** short-time Fourier transform, Morlet wavelets, Hilbert transform of band-passed signals for instantaneous amplitude and phase.
- **Aperiodic separation:** model the spectrum as aperiodic $P(f)=b-\log(k+f^\chi)$ plus Gaussian peaks (FOOOF / specparam; Donoghue et al. 2020). The aperiodic exponent χ is a proposed E/I balance marker (Gao, Peterson & Voytek 2017).
- **Bursts:** detect oscillatory events rather than averaging (cycle-by-cycle analysis, bycycle).

## Connectivity measures

| Measure | Type |
|---|---|
| Pearson correlation (functional connectivity) | undirected, linear |
| coherence $C_{xy}(f)=\frac{\lvert S_{xy}(f)\rvert^2}{S_{xx}S_{yy}}$ | frequency-resolved |
| phase-locking value, weighted phase-lag index (robust to volume conduction) | phase |
| Granger causality, transfer entropy | directed, predictive |
| DCM | model-based effective connectivity |

Volume conduction and common inputs create spurious connectivity; use source localization and lag-based measures.

## Dimensionality reduction and latent dynamics

- PCA, factor analysis, demixed PCA (dPCA; Kobak et al. 2016).
- **jPCA:** fits rotational dynamics $\dot x=Mx$ with $M$ skew-symmetric (Churchland et al. 2012).
- **GPFA:** Gaussian-process factor analysis for single-trial trajectories (Yu et al. 2009).
- **Dynamic mode decomposition (DMD):** best linear operator $X'\approx AX$; eigenvalues give frequencies and growth rates of modes.
- **LFADS:** sequential autoencoder inferring latent dynamics and inputs from spikes (Pandarinath et al. 2018); CEBRA for behavior-aligned embeddings (Schneider, Lee & Mathis 2023).
- **Switching linear dynamical systems:** discrete states each with linear dynamics (Linderman et al. 2017).
- **Topological data analysis:** persistent homology reveals rings and tori in population activity (Gardner et al. 2022).

## fMRI analysis

General linear model with HRF-convolved regressors; multivoxel pattern analysis (MVPA); representational similarity analysis; resting-state ICA and parcellations; graph metrics; hyperalignment for cross-subject alignment.

## Statistics pitfalls

Multiple comparisons (cluster-based permutation tests, FDR); circular analysis ("double dipping"; Kriegeskorte et al. 2009); pseudoreplication across trials vs animals; small samples in brain–behavior correlations require thousands of participants for reliable effects (Marek et al. 2022).
