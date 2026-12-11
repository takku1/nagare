# Dynamical Systems Foundations

Every neural theory of consciousness is ultimately a claim about dynamics: ignition (bistability), recurrence (settling), integration (coupling), criticality (scale-free fluctuations).

## 1. State space

$$\dot x = f(x, u; \theta), \quad x \in \mathbb{R}^n \qquad \text{or discrete} \qquad x_{t+1} = F(x_t, u_t; \theta)$$

- $x$: state, $u$: input, $\theta$: parameters (weights, gains).
- **Trajectory**: solution $x(t)$ from initial condition.
- **Flow** $\phi_t(x_0)$: map from initial state to state at time $t$.

## 2. Fixed points and linear stability

Fixed point $x^*$: $f(x^*) = 0$. Linearize: $\dot{\delta} = J\,\delta$, $J_{ij} = \partial f_i / \partial x_j |_{x^*}$.

| Eigenvalues of $J$ | Behavior |
|---|---|
| All $\operatorname{Re}\lambda < 0$ | stable node / focus |
| Any $\operatorname{Re}\lambda > 0$ | unstable |
| Mixed signs | saddle |
| Complex pair crossing imaginary axis | onset of oscillation (Hopf) |

Discrete maps: stable iff all $|\lambda| < 1$.

**Spectral radius** in RNNs $x_{t+1} = \tanh(W x_t + U u_t)$: near $\rho(W) \approx 1$ the network has long memory and rich transients (edge of chaos; echo state property typically for $\rho < 1$).

## 3. Bifurcations

Qualitative change in dynamics as a parameter crosses a critical value.

| Type | Normal form | Neural meaning |
|---|---|---|
| Saddle-node | $\dot x = \mu - x^2$ | onset/offset of a persistent state; **ignition**; hysteresis when paired |
| Pitchfork | $\dot x = \mu x - x^3$ | symmetry breaking; choice between two percepts |
| Transcritical | $\dot x = \mu x - x^2$ | exchange of stability |
| Hopf (supercritical) | $\dot z = (\mu + i\omega) z - |z|^2 z$ | oscillation onset; gamma/alpha rhythms |
| Homoclinic / SNIC | — | neuronal excitability classes (Izhikevich) |

**Hysteresis**: two saddle-nodes bound a bistable region. The system's state depends on history. Anesthesia shows hysteresis: emergence occurs at lower concentration than induction ("neural inertia", Friedman et al. 2010).

## 4. Attractors

| Attractor | Description | Neural use |
|---|---|---|
| Point | stable fixed point | memory retrieval (Hopfield), decision |
| Line / continuous | manifold of neutrally stable fixed points | working memory for continuous variables, head direction, integrators |
| Limit cycle | stable periodic orbit | rhythms, CPGs |
| Torus | quasi-periodic | coupled oscillators |
| Strange (chaotic) | fractal, sensitive dependence | irregular cortical activity |

**Lyapunov exponents**: $\lambda_i = \lim_{t\to\infty}\frac{1}{t}\ln\frac{\|\delta_i(t)\|}{\|\delta_i(0)\|}$. Largest $\lambda_1 > 0$ ⇒ chaos.

**Lyapunov function** $V(x)$ with $\dot V \le 0$ guarantees convergence: energy functions for Hopfield networks, free energy in PP.

**Basins of attraction**: regions of state space converging to each attractor. Perceptual categories ≈ basins; noise-driven switching between basins ≈ bistable perception.

## 5. Bistable perception as noisy attractor dynamics

Binocular rivalry / Necker cube models (Laing & Chow 2002; Moreno-Bote et al. 2007):

$$\tau \dot r_1 = -r_1 + S(I_1 - \beta r_2 - g a_1) + \eta_1, \qquad \tau_a \dot a_1 = -a_1 + r_1$$

(symmetrically for unit 2). Mutual inhibition $\beta$ gives two attractors; slow adaptation $a$ and noise $\eta$ drive alternations. Reproduces gamma-distributed dominance durations and Levelt's propositions.

## 6. Metastability

The brain rarely settles; it visits **quasi-stable states** and transitions between them.

- **Coordination dynamics** (Kelso): relative phase of coupled areas shows tendencies toward attractors without locking.
- **Heteroclinic channels** (Rabinovich et al. 2008): sequences of saddles connected by unstable manifolds produce reproducible transient sequences: "winnerless competition."
- Generalized Lotka–Volterra: $\dot x_i = x_i\big(\sigma_i - \sum_j \rho_{ij} x_j\big)$ with asymmetric $\rho$ produces stable heteroclinic sequences.
- Measure: variance over time of the Kuramoto order parameter (Shanahan 2010; Deco et al.).

Proposed link: conscious waking supports high metastability; anesthesia and NREM reduce the repertoire of visited states (Barttfeld et al. 2015, Demertzi et al. 2019).

## 7. Criticality

Systems poised near a phase transition show:
- **Power-law** distributions with no characteristic scale,
- Maximal dynamic range, information transmission and storage (Shew & Plenz 2013),
- Long-range spatial and temporal correlations,
- Critical slowing down.

**Neuronal avalanches** (Beggs & Plenz 2003): bursts of activity in cortical slices with size distribution $P(s) \propto s^{-3/2}$ and duration $P(T) \propto T^{-2}$, matching a critical branching process.

**Branching ratio** $\sigma = \langle\text{descendants}\rangle / \langle\text{ancestors}\rangle$: $\sigma < 1$ subcritical (activity dies), $\sigma = 1$ critical, $\sigma > 1$ supercritical (runaway).

Crackling-noise scaling relation: $\frac{\alpha - 1}{\tau - 1} = \frac{1}{\sigma\nu z}$ (with $P(s)\sim s^{-\tau}$, $P(T)\sim T^{-\alpha}$, $\langle s\rangle(T)\sim T^{1/\sigma\nu z}$).

**Long-range temporal correlations**: detrended fluctuation analysis (DFA) exponent $0.5 < \alpha < 1$ in alpha amplitude envelopes (Linkenkaer-Hansen et al. 2001).

Consciousness link `[supported]` partial: anesthesia and NREM shift cortex away from criticality (often subcritical); wake near-critical; psychedelics may push toward or past criticality. Evidence is mixed on whether cortex is critical, quasi-critical or slightly subcritical (Priesemann et al. 2014: "reverberating" regime, $\sigma \approx 0.98$).

## 8. Dimensionality and manifolds

- Neural population activity lies on **low-dimensional manifolds** relative to neuron count (Gallego et al. 2017).
- **Participation ratio**: $\mathrm{PR} = \frac{(\sum_i \lambda_i)^2}{\sum_i \lambda_i^2}$ for covariance eigenvalues $\lambda_i$; effective dimensionality.
- Dimensionality drops under anesthesia; it is high and flexible in wake.

## 9. Reservoir computing

Fixed random recurrent network + trained linear readout.
- **Echo state network** (Jaeger 2001), **liquid state machine** (Maass et al. 2002).
- Echo state property: dependence on initial conditions fades; input history becomes linearly decodable.
- Memory capacity $MC = \sum_k r^2(u_{t-k}, \hat u_{t-k}) \le N$.
- Best performance near the edge of stability.

## 10. Mapping to theories

| Theory | Dynamical claim |
|---|---|
| GNWT | saddle-node ignition; bistable global state; hysteresis |
| RPT | recurrent settling into a basin within sensory cortex |
| IIT | integration requires reentry; Φ depends on attractor-free causal structure (TPM), not trajectories |
| PP | gradient flow on free energy; $F$ is a Lyapunov function for inference |
| TTC / criticality accounts | scale-free spontaneous dynamics near criticality |
| Metastability accounts | rich repertoire of transient states; loss of repertoire ⇒ loss of consciousness |
