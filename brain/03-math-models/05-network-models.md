# Network models

## Rate networks

$$\tau\dot r_i=-r_i+\phi\Big(\sum_jW_{ij}r_j+I_i\Big)\qquad\text{or}\qquad \tau\dot x_i=-x_i+\sum_jW_{ij}\phi(x_j)+I_i.$$
The second form (currents $x$) is common in theory. Linear analysis: stability set by eigenvalues of $-I+W\phi'$.

### Random networks and chaos (Sompolinsky, Crisanti & Sommers 1988)

With $W_{ij}\sim\mathcal N(0,g^2/N)$ and $\phi=\tanh$: for $g<1$ activity decays to zero; for $g>1$ the network is chaotic with irregular fluctuations whose timescale lengthens as $g\to1^+$. Dynamic mean-field theory gives the autocorrelation self-consistently. The edge of chaos is where trained RNNs (reservoirs, FORCE) work best.

### Eigenvalue spectra

For random $W$ with variance $g^2/N$, eigenvalues fill a disk of radius $g$ (circular law). E/I-structured matrices with Dale's law have outliers and non-normality (Rajan & Abbott 2006). **Non-normal amplification:** with $W$ non-normal, transient growth occurs even when all eigenvalues are stable, a mechanism for amplifying specific patterns ("balanced amplification", Murphy & Miller 2009).

### Low-rank networks

$W=\frac1N\sum_{k=1}^Rm^{(k)}n^{(k)\top}+$ random part. Dynamics confine to a low-dimensional subspace spanned by $m^{(k)}$ and inputs; latent variables obey closed equations (Mastrogiuseppe & Ostojic 2018). Explains how trained RNNs solve tasks with few dimensions.

### Trained RNNs as models

Train an RNN on a task, then reverse-engineer its fixed points and linearized dynamics (Sussillo & Barak 2013). Used for context-dependent integration (Mante et al. 2013), multitask cognition (Yang et al. 2019), motor cortex (Sussillo et al. 2015).

**Reservoir computing:** fixed random recurrent network, trained linear readout (echo state networks, Jaeger 2001; liquid state machines, Maass et al. 2002). **FORCE learning** trains feedback through the readout to tame chaos (Sussillo & Abbott 2009).

## Spiking E/I networks

### Balanced networks (van Vreeswijk & Sompolinsky 1996)

$K$ connections per neuron with strength $J/\sqrt K$. Mean excitatory and inhibitory inputs are each $O(\sqrt K)$ but cancel to $O(1)$; the remaining fluctuations make firing irregular (Poisson-like) and the network responds quickly and linearly to input. Balance condition for population rates: $\sqrt K(J_{EE}r_E-J_{EI}r_I+I_E)\approx0$, giving rates linear in input.

### Brunel (2000) network

LIF neurons, 80% E / 20% I, sparse random connections, delays. Phase diagram in (relative inhibition $g$, external drive): synchronous regular (SR), asynchronous irregular (AI, the cortical-like state), synchronous irregular fast or slow (SI). Analyzed with Fokker–Planck mean-field theory.

### Inhibition-stabilized networks (ISN)

When recurrent excitation alone is unstable but inhibition stabilizes it, adding input to inhibitory cells *lowers* their rate (paradoxical effect; Tsodyks et al. 1997; Ozeki et al. 2009). Evidence suggests cortex operates as an ISN.

### Stabilized supralinear network (SSN)

$r=k[\cdot]_+^n$ with $n>1$ (Ahmadian, Rubin & Miller 2013; Rubin et al. 2015): weak input gives supralinear summation, strong input sublinear (normalization-like) summation; reproduces surround suppression and response normalization.

## Divisive normalization (canonical computation)

$$R_i=\frac{\gamma\,D_i^n}{\sigma^n+\sum_jw_{ij}D_j^n}.$$
Found from retina to cortex to decision-making (Carandini & Heeger 2012): contrast gain control, attention, cross-orientation suppression, value normalization. Circuit implementations: shunting inhibition, SSN dynamics, synaptic depression.

## Spiking networks that compute efficiently

**Spike coding networks** (Boerlin, Machens & Denève 2013): neurons spike only when that reduces the error of a linear readout $\hat x=D r$; produces balanced, irregular, robust, efficient codes; connectivity $W=-D^\top D$ is derived, not learned.

**Surrogate-gradient SNNs** (Neftci, Mostafa & Zenke 2019): replace the spike derivative with a smooth surrogate to train spiking networks by BPTT.

## Network motifs and structure

Cortical connectivity is not random: reciprocal connections and certain triplet motifs are overrepresented (Song et al. 2005); like-to-like connectivity among similarly tuned neurons (Ko et al. 2011). Connectome-constrained models (e.g. fly visual system; Lappalainen et al. 2024) predict activity from wiring plus task training.
