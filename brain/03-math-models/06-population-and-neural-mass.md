# Population and neural-mass models

Variables are averages over populations of thousands to millions of neurons. These models generate EEG/MEG/LFP-like signals and are the nodes in whole-brain models.

## Wilson–Cowan (1972)

$$\tau_E\dot E=-E+(1-r_EE)\,S_E(w_{EE}E-w_{EI}I+P),\qquad \tau_I\dot I=-I+(1-r_II)\,S_I(w_{IE}E-w_{II}I+Q),$$
with sigmoids $S$ and refractory factors $(1-rE)$ often dropped. Behaviors by parameters: single stable state, bistability (hysteresis, memory), limit cycles via Hopf bifurcation (E–I oscillation), excitable responses. Nullcline analysis in the $(E,I)$ plane is the standard tool.

## Jansen–Rit (1995) and Lopes da Silva (1974)

A cortical column with pyramidal cells, excitatory and inhibitory interneurons. Each population converts incoming firing rate into mean membrane potential by a second-order synaptic kernel and back by a sigmoid:
$$\ddot y+\frac2\tau\dot y+\frac1{\tau^2}y=\frac A\tau\,S(v),\qquad S(v)=\frac{2e_0}{1+e^{r(v_0-v)}}.$$
Output $y_1-y_2$ resembles EEG; produces alpha-like rhythms, and spike-wave epileptic activity at other parameters (Wendling et al. 2002 extended it to fast activity). Used in dynamic causal modeling for EEG/MEG.

## Exact mean field for QIF neurons (Montbrió, Pazó & Roxin 2015)

For a population of QIF neurons with Lorentzian-distributed excitability (centre $\bar\eta$, width Δ) and the Ott–Antonsen ansatz:
$$\tau\dot r=\frac{\Delta}{\pi\tau}+2rv,\qquad \tau\dot v=v^2+\bar\eta+J\tau r+I(t)-(\pi\tau r)^2.$$
Exact in the large-N limit, unlike heuristic rate models. Tracks within-population synchrony (the firing rate and mean voltage relate to the Kuramoto order parameter). Basis of "next-generation neural mass models" (Coombes & Byrne 2019), which capture event-related synchronization and desynchronization.

## Fokker–Planck population density

For noisy LIF neurons, the membrane potential density $P(V,t)$ obeys
$$\partial_tP=-\partial_V\Big[\frac{\mu-V}{\tau}P\Big]+\frac{\sigma^2}{2\tau}\partial_V^2P,$$
with absorbing boundary at threshold and reinjection at reset; the firing rate is the flux through threshold. Stationary rate (Siegert formula):
$$\frac1{r}=\tau_{\text{ref}}+\tau\sqrt\pi\int_{(V_r-\mu)/\sigma}^{(\theta-\mu)/\sigma}e^{u^2}(1+\operatorname{erf}u)\,du.$$
Used by Brunel (2000) for E/I network phase diagrams.

## Mean-field reductions of spiking networks

- **Dynamic mean-field / reduced Wong–Wang model** (Wong & Wang 2006; Deco et al. 2013): NMDA-gating variable $S$ per region,
  $$\dot S=-\frac S{\tau_S}+(1-S)\gamma H(x),\qquad H(x)=\frac{ax-b}{1-e^{-d(ax-b)}}.$$
  Used for decision-making (two competing populations) and for resting-state fMRI whole-brain models.
- **Adaptive mean-field (AdEx populations)** (di Volo et al. 2019): includes adaptation; reproduces up/down states of sleep and wake-like asynchronous states.

## Neural mass of the thalamocortical system

Robinson's corticothalamic model (see `08-neural-fields.md`) treats cortex and thalamus as coupled fields with a corticothalamic delay of ~80 ms; explains alpha frequency, sleep spectra and spike-wave seizures with few parameters.

## Linking to measurements

| Model output | Measurement |
|---|---|
| mean pyramidal membrane potential | EEG/MEG, LFP |
| mean firing rate | MUA, calcium population signals |
| synaptic activity → hemodynamics (Balloon–Windkessel) | fMRI BOLD |

## Limits

Population models assume large homogeneous groups and lose spike-level and cell-type detail unless explicitly added. Heuristic models (Wilson–Cowan) cannot represent synchrony within a population; exact mean fields can, but only for specific neuron models and heterogeneity distributions.
