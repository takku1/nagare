# Whole-brain models

Large-scale models place a population model at each brain region (node) and couple nodes through a structural connectome measured with diffusion MRI.

## General form

$$\dot x_i=f(x_i,\theta_i)+G\sum_jC_{ij}\,h\big(x_j(t-\tau_{ij})\big)+\eta_i(t),\qquad \tau_{ij}=\ell_{ij}/v,$$
where $C$ is the structural connectivity (fibre counts or density), $\ell_{ij}$ tract lengths, $v$ conduction speed, $G$ a global coupling scaled to fit data. Outputs go through a forward model to the measurement (Balloon–Windkessel for BOLD, a lead field for EEG/MEG).

## Common node models

| Node model | Used for |
|---|---|
| **Stuart–Landau / Hopf** (Deco et al. 2017) | resting-state fMRI FC and its dynamics; best fit when nodes sit near the bifurcation ($a\approx0$) |
| **reduced Wong–Wang / dynamic mean field** (Deco et al. 2013, 2014) | resting fMRI, effect of local E/I balance (feedback inhibition control) |
| **Kuramoto** (Cabral et al. 2011) | synchrony patterns, delays |
| **Jansen–Rit / Wilson–Cowan** | EEG/MEG rhythms, evoked responses |
| **next-generation neural mass** | synchrony-dependent EEG phenomena |
| **Epileptor** (Jirsa et al. 2014) | seizure onset, propagation and termination; personalized epilepsy surgery planning (the Virtual Epileptic Patient) |

## Key findings [LIT]

- Resting-state functional connectivity emerges from structure + noise + delays when the system is near criticality or a bifurcation; best fits occur at the edge of instability (Deco & Jirsa 2012).
- Heterogeneity matters: weighting local parameters by a cortical gradient (e.g. T1w/T2w myelin map or gene expression) improves fits markedly (Demirtaş et al. 2019; Wang et al. 2019).
- Neuromodulator receptor maps (PET atlases; Hansen et al. 2022) can parameterize regional gain, letting models simulate drugs (e.g. psychedelics through 5-HT2A density; Deco et al. 2018).
- Lesion simulation predicts effects of stroke or tumor on network function.

## Platforms

- **The Virtual Brain** (TVB; Sanz Leon et al. 2013): open simulator with connectomes, node models, forward models.
- **neurolib** (Cakan et al. 2023): Python whole-brain modeling and optimization.
- **EBRAINS** (Human Brain Project infrastructure).
- **Brain Modeling ToolKit, NEST, Arbor** for multiscale spiking models.

## Dynamic causal modeling (DCM)

Bayesian model comparison of *effective connectivity* (Friston, Harrison & Penny 2003). Bilinear neuronal model for fMRI:
$$\dot z=\Big(A+\sum_ju_jB^{(j)}\Big)z+Cu,$$
where $A$ is fixed coupling, $B^{(j)}$ modulation of coupling by input $j$, $C$ direct input; hemodynamics via Balloon–Windkessel. Parameters estimated by variational Bayes; models compared by free energy (approximate log evidence). Neural-mass versions for EEG/MEG (DCM for ERPs, canonical microcircuit DCM).

## Connectome-constrained detailed models

- **Drosophila:** whole-brain leaky integrate-and-fire models built directly from the FlyWire connectome, with transmitter identities predicting sign, reproduced sensorimotor pathways such as feeding initiation (Shiu et al. 2024) [K].
- **C. elegans:** biophysical whole-body models (OpenWorm).
- **Mouse:** Allen V1 model (Billeh et al. 2020); Blue Brain somatosensory microcircuit (Markram et al. 2015).

## Data-driven dynamical models

Fitting dynamics directly to activity: linear dynamical systems, switching LDS (Linderman et al. 2017), latent factor RNNs (LFADS; Pandarinath et al. 2018), and foundation-style models trained on many recordings. ZAPBench tests forecasting of whole-brain zebrafish activity [V] (`../04-reference/datasets.md`).

## Limits

Fits are underdetermined: different node models can fit FC equally well. Diffusion tractography misses or invents tracts and has no direction or sign. Static FC is a weak constraint; using dynamics (FCD, spectra, perturbation responses such as TMS-EEG) is more discriminating.
