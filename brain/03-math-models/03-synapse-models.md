# Synapse models

## Conductance-based synaptic current

$$I_{\text{syn}}(t)=g_{\text{syn}}(t)\,(V-E_{\text{syn}}),$$
with reversal potentials $E\approx0$ mV for AMPA/NMDA (excitatory), $\approx-70$ to $-80$ mV for GABA-A (Cl⁻), $\approx-90$ mV for GABA-B (K⁺). Current-based approximations ($I_{\text{syn}}=w\,s(t)$) are simpler but ignore that inhibition near rest acts mainly by shunting (raising conductance, which divides the response).

## Conductance time courses

- **Exponential:** $\tau\dot g=-g$, $g\to g+w$ per presynaptic spike.
- **Alpha function:** $g(t)=\bar g\frac{t}{\tau}e^{1-t/\tau}$.
- **Difference of exponentials:** $g(t)\propto e^{-t/\tau_d}-e^{-t/\tau_r}$.

Typical decay constants: AMPA ~2–5 ms, NMDA ~50–150 ms, GABA-A ~5–10 ms, GABA-B ~100–300 ms.

## NMDA receptor voltage dependence

Mg²⁺ block (Jahr & Stevens 1990):
$$I_{\text{NMDA}}=g_{\text{NMDA}}(t)\,B(V)\,(V-E),\qquad B(V)=\frac1{1+[\text{Mg}^{2+}]_o\,e^{-0.062V}/3.57}.$$
The product of glutamate binding and depolarization makes the receptor a coincidence detector; its slow decay supports persistent activity in working-memory models (Wang 1999).

## Kinetic (Markov) receptor models

Receptors cycle through closed, open and desensitized states with transmitter-dependent rates (Destexhe, Mainen & Sejnowski 1994). Example two-state scheme:
$$\dot r=\alpha[T](1-r)-\beta r,\qquad g=\bar g\,r.$$

## Stochastic release

Quantal model (del Castillo & Katz 1954): $N$ release sites, release probability $p$, quantal size $q$; mean response $Npq$, variance $Nq^2p(1-p)$. Binomial release makes single synapses unreliable; reliability comes from populations. Fluctuations may serve as sampling noise or regularization.

## Short-term plasticity: Tsodyks–Markram

$$\frac{dx}{dt}=\frac{1-x}{\tau_D}-u\,x\sum_k\delta(t-t_k),\qquad \frac{du}{dt}=\frac{U-u}{\tau_F}+U(1-u)\sum_k\delta(t-t_k),$$
$$\text{PSC amplitude at spike }k\propto A\,u_k^+x_k^-.$$

- $x$: fraction of available resources (depression, recovery $\tau_D$).
- $u$: utilization / release probability (facilitation, decay $\tau_F$).
- Depressing synapse: large $U$, $\tau_D\gg\tau_F$ (e.g. $U=0.5$, $\tau_D=800$ ms, $\tau_F=20$ ms). Facilitating: small $U$, $\tau_F\gg\tau_D$ (e.g. $U=0.15$, $\tau_F=1500$ ms, $\tau_D=200$ ms).
- Steady-state response to rate $r$ for a depressing synapse: $\propto\frac{U}{1+U r\tau_D}$, so efficacy × rate saturates: the synapse signals rate *changes* (Tsodyks & Markram 1997; Abbott et al. 1997).

**Rate version** (mean-field): replace spike sums by $r(t)$.

**Synaptic theory of working memory** (Mongillo, Barak & Tsodyks 2008): facilitation $u$ holds an item for ~1 s after activity stops; occasional population spikes refresh it. Memory is "activity-silent".

## Gap junctions

$I_{\text{gap}}=g_c(V_j-V_i)$: linear, bidirectional, fast; low-pass filters spikes; promotes synchrony among interneurons.

## Delays

Axonal conduction plus synaptic delay, $d_{ij}=\ell_{ij}/v+d_{\text{syn}}$; in network equations $s_j(t-d_{ij})$. Delays create oscillations and multistability in recurrent loops and are essential in whole-brain models. For a narrowband signal at frequency ω a delay is equivalent to a phase lag $\omega d$.

## Fast weights in ML terms

A synapse with short-term memory is a fast weight: $W_t=W_{\text{slow}}+A_t$, $A_t=\lambda A_{t-1}+\eta\,y_tx_t^\top$ (Ba et al. 2016; Schlag et al. 2021). Short-term plasticity neurons (STPN; Rodriguez, Guo & Moraitis 2022) learn per-synapse decay and learning rates by BPTT [V].
