# Single-neuron models

How individual cells compute, from biophysical to abstract. **Bottom line for rev15:** none of these needs to be simulated. Two ideas from this family are worth importing as abstractions: *excitability with recovery* (a unit that can switch between quiet and active regimes) and *compartments* (a unit that computes internally before it outputs).

## Hodgkin–Huxley (1952) [LIT]

Membrane voltage driven by voltage-gated Na⁺ and K⁺ conductances:

$$C_m\dot V=-\bar g_{\text{Na}}m^3h(V-E_{\text{Na}})-\bar g_{\text K}n^4(V-E_{\text K})-g_L(V-E_L)+I,\qquad \dot x=\alpha_x(V)(1-x)-\beta_x(V)x,\ x\in\{m,h,n\}.$$

Four state variables per compartment, stiff, expensive. Computational content: threshold, all-or-none spike, refractoriness, rhythmic firing under constant drive (a Hopf or SNIC bifurcation depending on parameters).

**Rev15:** absent, and should stay absent. What matters computationally is the bifurcation structure, which reduced models keep.

## FitzHugh–Nagumo (1961–62) [LIT]

Two-variable reduction: a fast voltage-like variable and a slow recovery variable.

$$\dot v=v-\tfrac{v^3}{3}-w+I,\qquad \tau\dot w=v+a-bw.$$

Computational content: excitability (sub-threshold inputs decay, supra-threshold ones produce a stereotyped excursion), refractoriness, relaxation oscillation.

**Rev15:** absent (corrected from "partial" in the starting note). Rev15 units are Stuart–Landau, which has no recovery variable and no threshold. [PROPOSAL] If an experiment needs units that respond *categorically* (fire or not) rather than linearly, a slow per-unit recovery variable on the modulus is the minimal import: $\dot r_i=\epsilon(\lvert z_i\rvert^2-r_i)$ feeding $-\kappa r_i$ into the radial term. This is also a form of spike-frequency adaptation, which acts as a high-pass filter and a short memory.

## Leaky integrate-and-fire (Lapicque 1907; modern form) [LIT]

$$\tau\dot V=-(V-V_{\text{rest}})+RI,\quad V\ge V_{\text{th}}\Rightarrow\text{spike},\ V\leftarrow V_{\text{reset}}.$$

The workhorse of spiking networks. Generalized LIF (GLIF) models with adaptation currents fit Allen Institute recordings well enough to classify cell types (Teeter et al. 2018) [V].

**Rev15:** absent. Spikes are a communication and energy choice, not a known computational necessity at our scale. Spiking would matter only for the Stage-5 efficiency question (H4) on neuromorphic hardware.

## Izhikevich (2003) [LIT]

$$\dot v=0.04v^2+5v+140-u+I,\quad \dot u=a(bv-u),\quad v\ge30\Rightarrow v\leftarrow c,\ u\leftarrow u+d.$$

Four parameters reproduce ~20 cortical firing patterns (regular spiking, bursting, chattering, fast spiking) at near-LIF cost.

**Rev15:** absent. Relevant only as evidence that a tiny parameter set can span many *dynamical regimes*. [ANALOGY] Rev15's per-unit $(\mu_i,\beta_i,\omega_i)$ already lets units occupy different regimes (decaying, neutral, limit cycle at radius $\sqrt{\mu_i/\beta_i}$); E23 shows the core tasks do not use that diversity.

## Cable theory (Rall, 1950s–60s) [LIT]

Passive dendrites as leaky cables: $\lambda^2\partial_x^2V=\tau\partial_tV+V$. Distal inputs are attenuated and delayed; branches can be electrically semi-independent. With active conductances, branches perform local nonlinear integration (dendritic spikes).

**Rev15:** absent. The computational import is compartmentalization: see M10.

## Summary for design

| Model | Import? | Why |
|---|---|---|
| Hodgkin–Huxley | no | cost without a computational gain we can name |
| FitzHugh–Nagumo | maybe, as slow recovery / adaptation on modulus | categorical response, high-pass memory |
| LIF / GLIF | no (until Stage 5 efficiency) | spikes are an implementation choice |
| Izhikevich | no | regime diversity already available via $(\mu,\beta,\omega)$ |
| cable theory | as abstraction only (M10) | compartments, local nonlinearity |
