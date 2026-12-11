# Population and oscillator models

Models where the variable is not a cell but a population, a phase or a field. This is the family rev15 actually belongs to.

## Wilson–Cowan (1972) [LIT]

Mean activity of interacting excitatory and inhibitory populations:

$$\tau_E\dot E=-E+\sigma(w_{EE}E-w_{EI}I+u_E),\qquad \tau_I\dot I=-I+\sigma(w_{IE}E-w_{II}I+u_I).$$

Produces fixed points, bistability, and E–I limit cycles (the basis of PING-style gamma). The key computational point: **oscillation is a property of the E–I loop, not of any single cell.**

**Rev15:** absent (no E/I split). M02 and M08 use this.

## Next-generation neural mass (Montbrió, Pazó & Roxin 2015) [K]

An exact mean-field reduction of a population of quadratic integrate-and-fire neurons to two variables, firing rate $r$ and mean voltage $v$:

$$\tau\dot r=\tfrac{\Delta}{\pi\tau}+2rv,\qquad \tau\dot v=v^2+\bar\eta+J\tau r-(\pi\tau r)^2+I.$$

Unlike Wilson–Cowan it tracks synchrony within the population. Relevant if we ever need a principled bridge from units to populations (H8, cross-scale integration).

## Stuart–Landau (Hopf normal form) [LIT]

$$\dot z=(\mu+\mathrm i\omega-\beta\lvert z\rvert^2)z+\text{input}.$$

Generic dynamics near a Hopf bifurcation: for $\mu<0$ a damped spiral, for $\mu>0$ a limit cycle at radius $\sqrt{\mu/\beta}$. **This is the rev15 unit** (§5.1 step 4: exact rotation by ω, radial term $(\mu-\beta\lvert z\rvert^2)z$, coupling $\widetilde Cz$, drive $w_t$). Rev15 initializes $\mu=0$, the bifurcation point, which is why memory is near-neutral (E1, E13).

Networks of coupled Stuart–Landau oscillators are a standard whole-brain model (e.g. the Hopf whole-brain model of Deco and colleagues) [K], with each node a brain region and coupling from a structural connectome. So rev15's fabric is, mathematically, a small learned version of a model already used to fit fMRI dynamics. That suggests a cheap validation: fit rev15 dynamics to a connectome-constrained Hopf model as a sanity check (`04-reference/datasets.md`).

## Kuramoto (1975, 1984) [LIT]

Phase-only oscillators with sinusoidal coupling:

$$\dot\theta_i=\omega_i+\tfrac{K}{N}\textstyle\sum_j\sin(\theta_j-\theta_i),\qquad re^{\mathrm i\psi}=\tfrac1N\sum_je^{\mathrm i\theta_j}.$$

The order parameter $r$ jumps from ~0 to >0 at a critical coupling. Rev15 already logs this $r(t)$ (§5.6) and treats synchrony as a diagnostic, never as evidence of computation (Schneider et al. 2021). Kuramoto is the phase-reduction limit of weakly coupled Stuart–Landau units, so rev15 contains it.

ML use: Artificial Kuramoto Oscillatory Neurons (AKOrN, Miyato et al. 2025) use Kuramoto-style updates for binding/grouping, already cited in rev15 (E3).

## Neural fields (Amari 1977; Wilson–Cowan 1973) [LIT]

Activity as a continuous field over cortical space:

$$\tau\partial_tu(x,t)=-u+\int w(x-y)f(u(y,t))\,dy+I(x,t).$$

With "Mexican hat" kernels (local excitation, broader inhibition) fields support localized bumps (working memory), traveling waves and pattern formation. The bump attractor is the continuous-attractor model of spatial working memory.

**Rev15:** no spatial embedding; units are an unordered set. [PROPOSAL] If Stage 2 organization is expected to produce locality, giving units positions and a distance cost on edges (wiring cost) is the minimal import; it also makes FlyWire/MICrONS-style structural comparisons meaningful.

## What rev15 should take from this family

1. **It is already a coupled Stuart–Landau network.** The literature on such networks (synchronization, metastability, chimeras) applies directly and can explain dynamics we see.
2. **Collective oscillation does not require oscillating units.** E–I loops oscillate with non-oscillating members. E23 (ω = 0 matches) refutes "individual rotation is needed for these tasks", not "collective rhythms matter". M08 tests the second.
3. **Inhibition is missing.** Every population model above has it; rev15 has only per-unit saturation. M02.
