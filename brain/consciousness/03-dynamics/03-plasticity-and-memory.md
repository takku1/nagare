# Plasticity, Memory and Self-Modifying Dynamics

Synaptic change on multiple timescales turns a dynamical system into one whose own dynamics are rewritten by its activity. Several consciousness theories depend on this: conscious access enables learning (GNWT), recurrence drives plasticity (RPT), learned meta-representations (radical plasticity HOT), open-ended learning as a marker (UAL).

## 1. Timescales

| Process | Timescale | Mechanism |
|---|---|---|
| Neural activity | ms | membrane dynamics |
| Short-term facilitation / depression | 10 ms – s | presynaptic resources, residual Ca²⁺ |
| Short-term potentiation | s – min | |
| Early LTP / LTD | min – h | AMPA receptor trafficking, phosphorylation |
| Late LTP, consolidation | h – days | protein synthesis, structural change |
| Systems consolidation | days – years | hippocampus → neocortex transfer, replay |
| Homeostatic scaling | h – days | global multiplicative scaling |

## 2. Hebbian family

**Hebb**: $\Delta w_{ij} = \eta\, x_i x_j$. Unstable (weights grow without bound).

**Covariance rule**: $\Delta w_{ij} = \eta\,(x_i - \langle x_i\rangle)(x_j - \langle x_j\rangle)$. Allows depression.

**Oja's rule** (1982): for $y = w^\top x$,

$$\Delta w = \eta\, y\,(x - y\,w)$$

Converges to the unit-norm principal eigenvector of $\langle x x^\top\rangle$: a neuron doing online PCA.

**BCM** (Bienenstock, Cooper & Munro 1982):

$$\Delta w = \eta\, x\, y\,(y - \theta_M), \qquad \theta_M = \langle y^2 \rangle$$

- Below threshold → LTD; above → LTP.
- **Sliding threshold** $\theta_M$ depends on the neuron's activity history: the rule for plasticity itself changes with experience = **metaplasticity** (Abraham & Bear 1996).
- Explains ocular dominance plasticity and selectivity development.

## 3. Spike-timing-dependent plasticity (STDP)

With $\Delta t = t_{\text{post}} - t_{\text{pre}}$ (Bi & Poo 1998):

$$\Delta w = \begin{cases} A_+\, e^{-\Delta t/\tau_+} & \Delta t > 0 \;\; \text{(LTP)} \\ -A_-\, e^{\Delta t/\tau_-} & \Delta t < 0 \;\; \text{(LTD)} \end{cases} \qquad \tau_\pm \approx 20\ \text{ms}$$

Causal ordering (pre before post) strengthens; reverse weakens. Implements temporal prediction: neurons learn to fire earlier in learned sequences.

## 4. Three-factor learning rules

Hebbian coincidence sets an **eligibility trace**; a neuromodulatory signal converts it to weight change:

$$\dot e_{ij} = -\frac{e_{ij}}{\tau_e} + \mathrm{STDP}_{ij}(t), \qquad \dot w_{ij} = \eta\, M(t)\, e_{ij}(t)$$

$M(t)$: dopamine, acetylcholine, noradrenaline. With dopamine as reward prediction error (Schultz, Dayan & Montague 1997):

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

Solves distal reward credit assignment (Izhikevich 2007; Frémaux & Gerstner 2016). Neuromodulators also set the **gain** and **precision** in PP accounts.

## 5. Homeostatic plasticity

**Synaptic scaling** (Turrigiano 1998): $w_{ij} \leftarrow w_{ij}\,\big(r_{\text{target}} / \bar r_i\big)^{\alpha}$. Multiplicative, preserves relative weights, stabilizes Hebbian learning.

**Synaptic homeostasis hypothesis** (Tononi & Cirelli 2003, 2014): wake causes net potentiation; NREM slow waves drive net downscaling, restoring signal-to-noise and energy budget. `[supported]` (ultrastructural synapse size changes, de Vivo et al. 2017).

## 6. Short-term synaptic dynamics

Tsodyks–Markram model, resources $x$, utilization $u$:

$$\dot x = \frac{1-x}{\tau_D} - u\,x\,\sum_k \delta(t - t_k), \qquad \dot u = \frac{U - u}{\tau_F} + U(1-u)\sum_k \delta(t - t_k)$$

Postsynaptic efficacy $\propto u x$. Depression-dominated or facilitation-dominated depending on $\tau_D, \tau_F$.

**Activity-silent working memory** (Mongillo, Barak & Tsodyks 2008): items held in facilitated synapses rather than persistent firing; reactivated by nonspecific input. Challenges the assumption that maintained content requires sustained spiking (relevant to GNWT vs IIT predictions about sustained activity).

## 7. Attractor memory

### Classical Hopfield network (1982)

Binary $s_i \in \{\pm1\}$, patterns $\xi^\mu$, $\mu = 1..P$:

$$w_{ij} = \frac{1}{N}\sum_\mu \xi_i^\mu \xi_j^\mu, \qquad s_i \leftarrow \operatorname{sign}\Big(\sum_j w_{ij} s_j\Big), \qquad E = -\tfrac{1}{2}\sum_{ij} w_{ij} s_i s_j$$

- $E$ is a Lyapunov function; stored patterns are local minima.
- Capacity: $P_{\max} \approx 0.138\,N$ (Amit, Gutfreund & Sompolinsky 1985); beyond it, spurious states dominate.

### Modern Hopfield / dense associative memory

Krotov & Hopfield (2016); Ramsauer et al. (2020). Stored patterns as columns of $X$, continuous state $\xi$:

$$E(\xi) = -\beta^{-1}\log\sum_\mu e^{\beta\,x_\mu^\top \xi} + \tfrac{1}{2}\xi^\top\xi + \text{const}$$

$$\xi^{\text{new}} = X\,\operatorname{softmax}\big(\beta X^\top \xi\big)$$

- Capacity exponential in dimension.
- The update is exactly transformer attention with $\xi$ as query and $X$ as keys/values.

## 8. Fast weights

Weights that change on the timescale of activity, acting as a short-term, content-addressable memory.

**Ba et al. (2016)**:

$$A(t) = \lambda A(t-1) + \eta\, h(t)\, h(t)^\top$$
$$h_{s+1}(t+1) = f\Big(\big[W h(t) + C x(t)\big] + A(t)\, h_s(t+1)\Big)$$

An inner loop of $s$ settling steps lets the hidden state be attracted toward recently stored activity patterns.

**Fast weight programmers** (Schmidhuber 1992; Schlag, Irie & Schmidhuber 2021): one network writes the weights of another. Linear attention is exactly this:

$$W_t = W_{t-1} + v_t\, \phi(k_t)^\top, \qquad y_t = W_t\, \phi(q_t)$$

Delta-rule version (removes interference):

$$W_t = W_{t-1} + \beta_t\big(v_t - W_{t-1}\phi(k_t)\big)\phi(k_t)^\top$$

Variants with gated decay ($W_t = \alpha_t W_{t-1} + \dots$) underlie recent linear-recurrent sequence models.

General form of a self-modifying recurrent system:

$$x_{t+1} = F(x_t, u_t; W + A_t), \qquad A_{t+1} = G(A_t, x_t, x_{t+1}; m_t)$$

with $m_t$ a modulatory signal gating the update. Equivalent to a two-timescale dynamical system; analysis via singular perturbation (slow manifold of $A$, fast dynamics of $x$).

## 9. Complementary learning systems

McClelland, McNaughton & O'Reilly (1995):
- **Hippocampus**: fast, sparse, pattern-separated episodic storage.
- **Neocortex**: slow, distributed, interleaved learning of statistical structure.
- **Replay** during rest and sleep transfers and interleaves, avoiding catastrophic interference.

**Catastrophic forgetting** in ANNs; **Elastic Weight Consolidation** (Kirkpatrick et al. 2017) penalizes changes in parameters with high Fisher information:

$$\mathcal{L}(\theta) = \mathcal{L}_B(\theta) + \sum_i \frac{\lambda}{2} F_i\,(\theta_i - \theta^*_{A,i})^2$$

## 10. Links to consciousness

| Finding / claim | Relevance |
|---|---|
| **Trace conditioning** (gap between CS and US) requires awareness of the contingency in humans; delay conditioning does not (Clark & Squire 1998) | conscious access enables certain learning; basis of UAL marker |
| Subliminal stimuli produce short-lived priming but little durable learning | GNWT: broadcast needed for durable encoding |
| Recurrent processing engages NMDA receptors, which gate plasticity | RPT: experience and learning share a mechanism (Lamme 2006) |
| Ketamine (NMDA antagonist) produces dissociation with preserved complexity | NMDA-dependent integration matters for content, not for complexity per se |
| Sleep downscaling and replay | consciousness-state cycles serve memory |
| Radical plasticity thesis (Cleeremans) | consciousness as learned self-model, a product of plasticity |
| Metaplasticity (BCM) | plasticity of plasticity; adaptive regulation of learning rate |
