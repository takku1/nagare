# Neural field models

Cortex treated as a continuous sheet: activity $u(x,t)$ at position $x$.

## Amari model (1977)

$$\tau\frac{\partial u(x,t)}{\partial t}=-u(x,t)+\int w(x-y)\,f\big(u(y,t)\big)\,dy+h+I(x,t).$$
- **Kernel** $w$: "Mexican hat" (local excitation, lateral inhibition), e.g. $w(x)=A_ee^{-x^2/2\sigma_e^2}-A_ie^{-x^2/2\sigma_i^2}$.
- With Heaviside $f$, Amari derived exact **bump solutions**: a localized region of activity of width $a$ exists and is stable when $W(a)+h=0$ and $w(a)<0$, where $W(a)=\int_0^aw(x)dx$.
- A bump persists after the input is removed: the field model of working memory and of head-direction or place representations. Being translation invariant, it is a continuous attractor (`09-attractor-networks.md`).
- Other solutions: traveling fronts (waves of activation), traveling pulses (with adaptation), periodic patterns (Turing-like instability of the uniform state).

## Wilson–Cowan field equations (1973)

Separate E and I fields with spatial kernels; produce traveling waves, spatial patterns and oscillations. **Turing instability:** linearizing about a homogeneous state, a perturbation $e^{ikx+\lambda t}$ grows when $\lambda(k)>0$ for some $k\ne0$, giving stripes or spots. Ermentrout & Cowan (1979) used this to explain visual hallucination geometry (spirals, tunnels, lattices) via the retinocortical log-polar map.

## Waves with delays

Including axonal conduction delays $\lvert x-y\rvert/v$:
$$u(x,t)=\int\eta(t-s)\int w(x-y)\,f\big(u(y,s-\lvert x-y\rvert/v)\big)\,dy\,ds.$$
Delays create oscillatory instabilities (wave bifurcations) that uniform delays do not.

## Robinson corticothalamic field model

Damped wave equation for cortical pulse density φ (Robinson, Rennie & Wright 1997):
$$\Big[\frac1{\gamma^2}\frac{\partial^2}{\partial t^2}+\frac2\gamma\frac\partial{\partial t}+1-r^2\nabla^2\Big]\phi(\mathbf r,t)=S\big(V(\mathbf r,t)\big),$$
coupled to thalamic relay and reticular populations with a corticothalamic loop delay $t_0\approx80$ ms. A handful of physiological parameters reproduce the EEG spectrum (1/f background, alpha and beta peaks), sleep spectra, evoked responses and absence seizures.

## Pattern formation and geometry

- **Eigenmodes of the cortical surface:** solutions of the wave or diffusion equation on the folded cortex. Pang et al. (2023) reported that these geometric eigenmodes reconstruct task and resting fMRI better than connectome eigenmodes [DEBATED], an argument for neural-field-style dynamics.
- **Spiral waves** observed in cortex during sleep-like states and in slices.
- **Stochastic neural fields:** noise makes bumps diffuse, $\langle\Delta x^2\rangle\propto Dt$, predicting that working-memory errors grow with delay length, as seen behaviorally.

## Analysis toolbox

Linear stability via Fourier transform of the kernel; Evans functions for traveling wave stability; interface dynamics for Heaviside fields; numerical simulation on meshes of the cortical surface.

## Reviews

Coombes (2005) *Biol Cybern*; Bressloff (2012) *J Phys A* "Spatiotemporal dynamics of continuum neural fields"; Coombes, beim Graben, Potthast & Wright (eds.) *Neural Fields* (2014).
