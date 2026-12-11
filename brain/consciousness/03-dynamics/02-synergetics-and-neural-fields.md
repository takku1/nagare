# Synergetics, Neural Fields and Synchronization

How micro-level interactions produce macro-level order, and how that order constrains the micro level (circular causality).

## 1. Synergetics (Haken 1977, 1983)

### Setup

Many components with state $q \in \mathbb{R}^N$:

$$\dot q = N(q, \alpha) + F(t)$$

$\alpha$: control parameter, $F$: fluctuations. Near a reference state $q_0$, linearize: $\dot{\delta q} = L(\alpha)\,\delta q$, eigenmodes $v_k$ with eigenvalues $\lambda_k(\alpha)$.

### Instability and mode separation

Approaching an instability, a few modes have $\operatorname{Re}\lambda_u \to 0^-$ (or cross zero): **unstable / slow modes**. The rest remain strongly damped: **stable / fast modes**.

Expand $q = q_0 + \sum_u \xi_u v_u + \sum_s \xi_s v_s$.

### Slaving principle

Fast modes relax quickly and follow the slow ones adiabatically:

$$\dot\xi_s \approx 0 \;\;\Rightarrow\;\; \xi_s = h_s(\xi_u)$$

The system's high-dimensional dynamics collapse onto a low-dimensional **center manifold** governed by the **order parameters** $\xi_u$:

$$\dot\xi_u = \lambda_u \xi_u + g_u(\xi_u, h(\xi_u)) + \tilde F_u(t)$$

### Circular causality

- **Bottom-up**: components' interactions generate the order parameters.
- **Top-down**: order parameters enslave the components.

No component sets the macro pattern; the pattern is not separate from the components. This is the formal core of "emergence with downward constraint," without extra causal powers.

### Canonical examples

| System | Control parameter | Order parameter |
|---|---|---|
| Laser | pump power | field amplitude |
| Rayleigh–Bénard convection | temperature gradient | roll amplitude |
| Ferromagnet | temperature | magnetization |
| Bimanual coordination | movement frequency | relative phase |

## 2. Haken–Kelso–Bunz (HKB) model (1985)

Relative phase $\phi$ between two rhythmically moving limbs:

$$\dot\phi = -a\sin\phi - 2b\sin 2\phi = -\frac{dV}{d\phi}, \qquad V(\phi) = -a\cos\phi - b\cos 2\phi$$

- Stable states: in-phase ($\phi = 0$) always; anti-phase ($\phi = \pi$) only when $b/a > 1/4$.
- Increasing movement frequency lowers $b/a$ → anti-phase loses stability → spontaneous transition to in-phase.
- Predicts critical fluctuations and critical slowing near transition `[established]` (Kelso 1984; Schöner, Haken & Kelso 1986).
- Extended form adds symmetry-breaking $\delta\omega$: $\dot\phi = \delta\omega - a\sin\phi - 2b\sin2\phi + \sqrt{Q}\,\xi_t$, giving **metastability** when no fixed points exist (relative phase lingers near former attractors).

## 3. Wilson–Cowan population model (1972)

Excitatory $E$ and inhibitory $I$ population activities:

$$\tau_E \dot E = -E + (1 - r_E E)\,S_E\big(w_{EE}E - w_{EI}I + P\big)$$
$$\tau_I \dot I = -I + (1 - r_I I)\,S_I\big(w_{IE}E - w_{II}I + Q\big)$$

$S$: sigmoid; $r$: refractory factors; $P, Q$: external drive.
Regimes: single stable state, bistability (up/down states), limit cycles (E–I oscillations, gamma via PING/ING mechanisms). The base unit of many whole-brain models.

## 4. Neural field theory

### Amari field (1977)

Activity $u(x,t)$ on a continuous cortical sheet:

$$\tau\,\frac{\partial u(x,t)}{\partial t} = -u(x,t) + \int_\Omega w(x - y)\, f\big(u(y,t)\big)\,dy + h + s(x,t)$$

- $w$: connectivity kernel, typically **Mexican hat** (local excitation, broader inhibition): $w(r) = A e^{-r^2/2\sigma_e^2} - B e^{-r^2/2\sigma_i^2}$.
- $h$: resting level; $s$: input.
- Solutions: **bumps** (localized persistent activity → working memory, attractor networks), traveling waves, Turing patterns.
- Bump existence (Heaviside $f$): width $a$ satisfies $W(a) + h = 0$ with $W(a) = \int_0^a w(r)\,dr$; stable if $w(a) < 0$.

### Turing instability

Linearize around a homogeneous state $u_0$: perturbation $e^{\lambda t + ikx}$ gives

$$\tau\lambda(k) = -1 + f'(u_0)\,\hat w(k)$$

Pattern with wavenumber $k^*$ appears when $f'(u_0)\,\hat w(k^*) > 1$ at the peak of the Fourier transform $\hat w$. Used to explain visual hallucination geometry (Ermentrout & Cowan 1979; Bressloff et al. 2001): form constants on V1 mapped through the retinocortical log-polar transform.

### Corticothalamic neural field theory (Robinson et al.)

Damped wave equations with axonal propagation and corticothalamic delays reproduce EEG spectra (alpha peak, 1/f), sleep stages and seizures from physiological parameters.

## 5. Synchronization: Kuramoto model

$N$ phase oscillators with natural frequencies $\omega_i \sim g(\omega)$:

$$\dot\theta_i = \omega_i + \frac{K}{N}\sum_{j=1}^N \sin(\theta_j - \theta_i)$$

**Order parameter**: $\quad r\,e^{i\psi} = \frac{1}{N}\sum_j e^{i\theta_j}$, so $\dot\theta_i = \omega_i + K r \sin(\psi - \theta_i)$ (mean-field).

- $r \approx 0$: incoherent; $r \to 1$: synchronized.
- Critical coupling (unimodal symmetric $g$): $K_c = \dfrac{2}{\pi g(0)}$.
- Lorentzian $g$ with width $\gamma$: $K_c = 2\gamma$ and $r = \sqrt{1 - K_c/K}$ for $K > K_c$ (Ott–Antonsen reduction).
- Extensions: networks with adjacency $A_{ij}$, delays, phase lags (Sakaguchi), chimera states (coexisting synchrony and incoherence).

**Metastability index**: temporal standard deviation of $r(t)$. **Synchrony**: its mean.

Neural relevance:
- Phase-locking value: $\mathrm{PLV} = \big|\frac{1}{T}\sum_t e^{i(\phi_1(t) - \phi_2(t))}\big|$.
- Communication through coherence (Fries 2005, 2015): effective connectivity gated by phase alignment.
- Too much synchrony (seizure, NREM slow waves) and too little both associate with unconsciousness.

## 6. Whole-brain models

- Nodes: Wilson–Cowan, Stuart–Landau (Hopf normal form), or dynamic mean-field models, coupled by structural connectome $C_{ij}$ with delays $\tau_{ij} = d_{ij}/v$.
- Hopf whole-brain model (Deco et al. 2017): $\dot z_j = (a_j + i\omega_j) z_j - |z_j|^2 z_j + G\sum_k C_{jk}(z_k - z_j) + \beta\eta_j$. Fits best near $a \approx 0$ (bifurcation point) for waking fMRI; anesthesia and sleep fit with shifted parameters.
- Used to test "in silico" which perturbations restore conscious-like dynamics in DoC (Deco et al.).

## 7. Connections to consciousness theories

| Concept | Theory link |
|---|---|
| Order parameter enslaving components | GNWT ignition as a global order parameter; IIT's macro grain exclusion |
| Circular causality | integration with top-down constraint (RPT feedback, PP predictions) |
| Bumps and attractor fields | persistent content, working memory (GNWT sustained activity) |
| Turing patterns in V1 | structure of hallucinations (PP: priors without data) |
| Kuramoto $r$ and metastability | synchrony/binding accounts; repertoire accounts of conscious state |
| Whole-brain criticality (Hopf at $a\approx0$) | criticality accounts; TTC |
