# Single-neuron models

## Hodgkin–Huxley (1952)

$$C_m\frac{dV}{dt}=-\bar g_{\text{Na}}m^3h(V-E_{\text{Na}})-\bar g_{\text K}n^4(V-E_{\text K})-g_L(V-E_L)+I_{\text{ext}}$$
$$\frac{dx}{dt}=\alpha_x(V)(1-x)-\beta_x(V)x=\frac{x_\infty(V)-x}{\tau_x(V)},\qquad x\in\{m,h,n\}.$$

Squid-axon values: $C_m=1\,\mu\text F/\text{cm}^2$, $\bar g_{\text{Na}}=120$, $\bar g_{\text K}=36$, $g_L=0.3\,\text{mS/cm}^2$, $E_{\text{Na}}=50$, $E_{\text K}=-77$, $E_L=-54.4$ mV. Produces threshold, spike, refractoriness and repetitive firing. Onset of firing is a **subcritical Hopf** bifurcation: firing starts at a nonzero frequency (class II excitability). Extended with dozens of other channel types (Ca²⁺, A-type K⁺, h-current, Ca²⁺-activated K⁺) in modern conductance-based models.

## Morris–Lecar (1981)

Two variables (voltage and K⁺ activation $w$, with instantaneous Ca²⁺ activation):
$$C\dot V=-g_{\text{Ca}}m_\infty(V)(V-E_{\text{Ca}})-g_{\text K}w(V-E_{\text K})-g_L(V-E_L)+I,\qquad \dot w=\phi\frac{w_\infty(V)-w}{\tau_w(V)}.$$
Depending on parameters, onset is a Hopf (class II) or a saddle-node on invariant circle, SNIC (class I: arbitrarily low firing rates). The standard teaching model for excitability classes.

## FitzHugh–Nagumo (1961–62)

$$\dot v=v-\tfrac{v^3}{3}-w+I,\qquad \tau\dot w=v+a-bw.$$
Cubic fast nullcline, linear slow nullcline. Excitable (one stable rest state with a large excursion for supra-threshold kicks), oscillatory (relaxation oscillations), or bistable depending on $I,a,b$. Used for spiral waves in cardiac and cortical tissue.

## Excitability classes (Hodgkin 1948; Rinzel & Ermentrout 1989)

| Class | Bifurcation at onset | f–I curve | Phase-response curve |
|---|---|---|---|
| I (integrator) | SNIC | continuous from 0 Hz | type I: advances only |
| II (resonator) | Hopf | jumps to a nonzero rate | type II: advances and delays |

PRC type determines how neurons synchronize (`07-oscillator-models.md`).

## Integrate-and-fire family

**Leaky integrate-and-fire (LIF):**
$$\tau_m\dot V=-(V-E_L)+R_mI(t);\qquad V\ge V_{\text{th}}\Rightarrow\text{spike},\ V\to V_r,\ \text{refractory }\tau_{\text{ref}}.$$
f–I curve: $f=\big[\tau_{\text{ref}}+\tau_m\ln\frac{RI}{RI-(V_{\text{th}}-E_L)}\big]^{-1}$ for $RI>V_{\text{th}}-E_L$.

**Quadratic integrate-and-fire (QIF)**, the normal form of class I excitability (theta neuron after the change $V=\tan(\theta/2)$):
$$\tau\dot V=V^2+I,\quad V\to\infty\Rightarrow V\to-\infty.$$

**Exponential (EIF) and adaptive exponential (AdEx)** (Brette & Gerstner 2005):
$$C\dot V=-g_L(V-E_L)+g_L\Delta_T e^{(V-V_T)/\Delta_T}-w+I,\qquad \tau_w\dot w=a(V-E_L)-w,\quad \text{spike: }V\to V_r,\ w\to w+b.$$
Captures adaptation, bursting, delayed firing with two variables and fits cortical cells well.

**GLIF** (generalized LIF; Teeter et al. 2018): LIF plus after-spike currents, adaptive threshold and reset rules; the Allen Institute fits these to recorded mouse and human cells.

**Spike response model / escape noise** (Gerstner): a kernel formulation $V(t)=\sum\eta(t-\hat t)+\int\kappa(s)I(t-s)ds$ with stochastic firing intensity $\rho=f(V-\vartheta)$, equivalent to a GLM.

## Izhikevich (2003)

$$\dot v=0.04v^2+5v+140-u+I,\qquad \dot u=a(bv-u),\qquad v\ge30\text{ mV}\Rightarrow v\leftarrow c,\ u\leftarrow u+d.$$
Four parameters reproduce regular spiking (a=0.02, b=0.2, c=−65, d=8), intrinsically bursting, chattering, fast spiking, thalamocortical and resonator behaviors at very low cost.

## Statistical neuron models

**Linear–nonlinear–Poisson (LNP):** rate $r(t)=f\big((k*s)(t)\big)$, spikes Poisson with rate $r$.
**Generalized linear model (GLM)** (Pillow et al. 2008): $\lambda(t)=\exp\big(k*s+h*y_{\text{hist}}+\sum_jc_j*y_j+b\big)$, adding spike history (refractoriness, bursting) and coupling to other cells. Convex to fit; standard for retina and cortex.

## Stochastic channels

Finite channel numbers make conductances noisy; modeled by Markov chains or Langevin approximations (Fox 1997). Channel noise causes spontaneous spikes and timing jitter in small axons.

## Practical comparison

| Model | State vars | Biophysical | Cost | Use |
|---|---|---|---|---|
| HH / conductance-based | 4+ per compartment | yes | high | channels, drugs, detailed circuits |
| Morris–Lecar, FHN | 2 | partly | low | excitability theory, waves |
| LIF, QIF | 1 | no | very low | large network theory |
| AdEx, Izhikevich | 2 | no | low | realistic firing in large networks |
| GLM / LNP | kernels | no | fitting | data analysis, encoding/decoding |

Simulators: NEURON, NEST, Brian2, GeNN, Arbor; NeuroML for model exchange.
