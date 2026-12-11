# Attractor networks

An attractor is a state (or set of states) the dynamics return to after small perturbations. Attractor networks hold memories as stable activity patterns.

## Hopfield network (1982)

Binary units $s_i=\pm1$, symmetric weights, asynchronous updates $s_i\leftarrow\operatorname{sign}(\sum_jW_{ij}s_j)$, energy
$$E=-\tfrac12\sum_{ij}W_{ij}s_is_j,\qquad W_{ij}=\frac1N\sum_{\mu=1}^P\xi_i^\mu\xi_j^\mu\ (W_{ii}=0).$$
Energy never increases, so the network falls into minima. Stored patterns are minima while $P<\alpha_cN$, $\alpha_c\approx0.138$ (Amit, Gutfreund & Sompolinsky 1985); beyond that, retrieval collapses into spurious states. Continuous version (Hopfield 1984) with graded units and the same energy logic. Sparse patterns raise capacity to $\sim N/(a\lvert\ln a\rvert)$ for coding level $a$ (Tsodyks & Feigel'man 1988).

## Complex-valued (phasor) attractors

Units are phases $e^{\mathrm i\theta_i}$; weights $W_{ij}=\frac1N\sum_\mu\xi_i^\mu\bar\xi_j^\mu$ store phase patterns; dynamics are Kuramoto-like with learned coupling (Noest 1988; Aoyagi 1995). Memory = a phase-locked configuration, retrievable from a partial cue, invariant to a global phase shift.

## Modern Hopfield networks

Energy with a steep separation function $F$: $E=-\sum_\mu F(\xi^{\mu\top}s)$. Polynomial $F$ gives capacity $\sim N^{n-1}$ (Krotov & Hopfield 2016); exponential gives exponential capacity, and the continuous update
$$s^{\text{new}}=X\,\operatorname{softmax}(\beta X^\top s)$$
is transformer attention (Ramsauer et al. 2021). Biologically plausible versions use hidden "memory neurons" with two-body interactions (Krotov & Hopfield 2021).

## Continuous attractors

A continuous family of stable states (a line, ring, plane or torus), neutrally stable along the manifold and stable across it.

**Ring attractor** (head direction; Zhang 1996; Skaggs et al. 1995). Units indexed by preferred angle θ with translation-invariant connectivity $w(\theta-\theta')=J_0+J_1\cos(\theta-\theta')$. For large enough $J_1$ the network supports an activity bump at any angle. **Path integration:** asymmetric connectivity proportional to angular velocity $\omega$,
$$w_\omega(\theta-\theta')=w(\theta-\theta')+\omega\,\gamma\,w'(\theta-\theta'),$$
moves the bump at a speed proportional to ω, so the bump position integrates angular velocity. In *Drosophila* this circuit is identified in the connectome: E-PG neurons hold the bump, P-EN neurons offset by one column shift it (Kim et al. 2017; Hulse et al. 2021) [V].

**Line attractors / neural integrators.** The oculomotor integrator holds eye position by summing velocity commands: a linear network with one eigenvalue exactly at 1 (continuous time: 0), $\tau\dot x=-x+Wx+bu$ with $Wv=v$, so $x$ along $v$ integrates $u$ (Seung 1996). Fine-tuning is required: a 1% mistuning causes drift; proposed fixes include bistable dendritic or cellular mechanisms (Koulakov et al. 2002) and feedback learning. Line attractors also appear in evidence accumulation and in trained RNNs (Mante et al. 2013) and in hypothalamic states (Nair et al. 2023).

**Grid-cell attractors.** 2D continuous attractor on a torus; Mexican-hat connectivity on a sheet produces a hexagonal pattern; velocity-dependent asymmetric connections shift it (Burak & Fiete 2009). Toroidal topology of grid-cell population activity confirmed with topological data analysis (Gardner et al. 2022).

## Discrete attractors with biologically realistic spiking

Wang (1999, 2002): recurrent excitation via slow NMDA synapses plus inhibition yields persistent states (working memory) and winner-take-all decisions between two populations; the slow NMDA time constant (~100 ms) makes the dynamics slow enough to integrate evidence.

## Beyond fixed points

- **Limit cycles** (rhythmic patterns) and **heteroclinic channels** (sequences of saddles: "winnerless competition"; Rabinovich et al. 2001), used to model sequential memory.
- **Sequences in asymmetric Hopfield nets:** $W=\sum_\mu\xi^{\mu+1}\xi^{\mu\top}$ with delayed synapses cycles through patterns (Sompolinsky & Kanter 1986).
- **Attractor landscape changes with modulation:** neuromodulators deepen or flatten basins, trading stability for flexibility (Durstewitz & Seamans 2008).

## Reviews

Khona & Fiete (2022) "Attractor and integrator networks in the brain", *Nat Rev Neurosci*; Amit (1989) *Modeling Brain Function*; Chaudhuri & Fiete (2016) on computational principles of memory.
