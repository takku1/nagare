# Criticality and dynamical regimes

## The critical brain hypothesis

Neural networks may operate near a **critical point** between a quiescent (subcritical) phase where activity dies out and an active (supercritical) phase where it explodes. At criticality, dynamic range, information transmission, sensitivity and memory are theoretically maximized (Kinouchi & Copelli 2006; Shew & Plenz 2013).

## Branching process picture

Each active unit activates on average σ others in the next time step (branching ratio):
- σ < 1: activity decays (subcritical);
- σ = 1: critical;
- σ > 1: activity grows (supercritical).

At σ = 1, avalanche sizes $S$ and durations $T$ follow power laws: $P(S)\propto S^{-3/2}$, $P(T)\propto T^{-2}$ (mean-field exponents), with scaling $\langle S\rangle(T)\propto T^{\gamma}$ and the crackling-noise relation $\gamma=\frac{\alpha_T-1}{\alpha_S-1}$ ($\gamma=2$ in mean field).

## Evidence [DEBATED]

- **Neuronal avalanches:** in cortical slices, LFP events cascade with $P(S)\propto S^{-1.5}$ (Beggs & Plenz 2003); seen in vivo and in human MEG/ECoG.
- **Long-range temporal correlations** in alpha amplitude (detrended fluctuation analysis exponent 0.5–1; Linkenkaer-Hansen et al. 2001).
- **Reverberating, slightly subcritical** dynamics: in vivo spiking estimates of σ ≈ 0.98–0.99 using a subsampling-robust estimator (Wilting & Priesemann 2018).
- **Critiques:** power laws can arise without criticality (thresholding noise, neutral dynamics, mixing timescales; Touboul & Destexhe 2017); fitting power laws needs rigorous statistics (Clauset, Shalizi & Newman 2009).
- **Self-organized criticality** via homeostatic and synaptic mechanisms (e.g. short-term depression; Levina, Herrmann & Geisel 2007) and loss of criticality in sleep deprivation and epilepsy (Meisel et al.) are proposed links.

## Edge of chaos

For random rate networks with gain $g$, the transition at $g=1$ from a stable fixed point to chaos (`05-network-models.md`) is another "critical" boundary; reservoir computing works best near it (Bertschinger & Natschläger 2004). Largest Lyapunov exponent $\lambda_{\max}\approx0$ characterizes the edge. Spiking networks can show "stable chaos" with negative Lyapunov exponents yet irregular activity.

## Regimes of cortical activity

| Regime | Signature | Where |
|---|---|---|
| asynchronous irregular | low correlations, Poisson-like spiking | awake, attentive cortex |
| synchronous irregular / oscillatory | population rhythms, irregular cells | gamma, beta, sleep spindles |
| up/down states | ~1 Hz alternation of activity and silence | slow-wave sleep, anaesthesia |
| bursting / seizures | hypersynchrony | epilepsy |
| metastable | transient partially synchronized patterns, switching | resting state |

**Metastability** (Kelso; Tognoli & Kelso 2014): the system has no stable attractors but lingers near "ghosts" of attractors, giving flexible switching. Quantified as variance of the Kuramoto order parameter over time.

**Multistability and noise-driven switching:** resting-state dynamics as noise-driven exploration of multiple attractors (Deco & Jirsa 2012).

## Dynamical systems toolkit

- Fixed points, linearization, eigenvalues, Jacobian.
- **Bifurcations:** saddle-node, Hopf (super/subcritical), SNIC, homoclinic, period doubling; codimension-two points (Bogdanov–Takens, Bautin).
- Lyapunov exponents, attractor dimension, recurrence quantification.
- **Fast–slow (singular perturbation)** analysis for bursting: classify bursters by the bifurcations of the fast subsystem as the slow variable changes (Rinzel; Izhikevich 2000).
- Numerical continuation: AUTO, MatCont, PyDSTool.

## Measures from data

Avalanche analysis with binning chosen from inter-event intervals; branching ratio with MR estimator; DFA and power spectral exponent; perturbational complexity index (Casali et al. 2013) from TMS-EEG, which distinguishes conscious from unconscious states.
