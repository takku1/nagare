# Dendrites and cable theory

## Cable equation (Rall)

For a passive cylindrical dendrite with membrane time constant $\tau_m=r_mc_m$ and length constant $\lambda=\sqrt{r_m/r_i}$:
$$\lambda^2\frac{\partial^2V}{\partial x^2}=\tau_m\frac{\partial V}{\partial t}+V-E_L-r_mi_{\text{inj}}(x,t).$$

- Steady-state decay from a point input: $V(x)=V_0e^{-\lvert x\rvert/\lambda}$ (infinite cable). Typical $\lambda$: a few hundred µm to ~1 mm.
- Distal inputs arrive attenuated and slower, with broader time course (low-pass filtering).
- **Electrotonic length** $L=\ell/\lambda$ measures how compact a neuron is.
- **Rall's 3/2 rule:** if at every branch point $d_{\text{parent}}^{3/2}=\sum d_{\text{child}}^{3/2}$, a dendritic tree collapses into an equivalent cylinder.

## Compartmental models

Discretize the neuron into isopotential compartments coupled by axial conductances:
$$C_j\dot V_j=-\sum_{\text{channels}}I_{\text{ion},j}+\sum_{k\in\text{nbr}(j)}g_{jk}(V_k-V_j)+I_{\text{syn},j}.$$
Reconstructed morphologies run to thousands of compartments (NEURON simulator). Reduced two- or three-compartment models (soma + dendrite, or soma + basal + apical tuft) keep the key interactions; Pinsky–Rinzel (1994) is the classic two-compartment CA3 model producing bursts.

## Active dendrites

Voltage-gated channels make dendrites nonlinear (London & Häusser 2005; Stuart & Spruston 2015):
- **NMDA spikes / plateaus** in thin basal and tuft branches: local, supralinear responses when clustered inputs coincide.
- **Na⁺ dendritic spikes** and **back-propagating action potentials** (bAPs) carrying output timing back to synapses (key for STDP).
- **Ca²⁺ spikes** at the apical tuft of L5 pyramidal cells. **BAC firing:** a bAP coinciding with distal tuft input triggers a Ca²⁺ spike and a burst, a multiplicative coincidence of bottom-up (basal) and top-down (apical) input (Larkum et al. 1999).
- **Shunting inhibition** placed on the path to the soma can veto specific branches.

## Neurons as networks

**Two-layer model** (Poirazi, Brannon & Mel 2003): each branch applies a sigmoid to its summed input, and the soma sums branch outputs:
$$y=g\Big(\sum_b\alpha_b\,s\big(\textstyle\sum_{i\in b}w_iX_i\big)\Big).$$
This predicted firing of a detailed CA1 model far better than a point neuron.

**Deep-network equivalent** (Beniaguev, Segev & London 2021): reproducing a detailed L5 pyramidal cell's input–output at ms resolution needed a temporal convolutional network 5–8 layers deep; removing NMDA receptors reduced it to one hidden layer.

**Computations shown in dendrites:** direction selectivity (starburst amacrine cells), coincidence detection (auditory brainstem), XOR in human L2/3 dendrites via a dendritic Ca²⁺ action potential with non-monotonic amplitude (Gidon et al. 2020), branch-specific plasticity and memory storage (synaptic clustering).

## Dendritic theories of learning

- Apical dendrites as a separate channel for top-down or error signals, enabling local credit assignment (Guerguiev, Lillicrap & Richards 2017; Sacramento et al. 2018; Payeur et al. 2021 burst-dependent plasticity).
- Active dendrites as context gates that select task-specific subnetworks for continual learning (Iyer et al. 2022).

## Practical notes

- Point neurons are adequate for many network questions; dendrites matter when inputs combine nonlinearly or when top-down and bottom-up need to interact multiplicatively.
- Morphologies: NeuroMorpho.org; Allen Cell Types Database reconstructions.
