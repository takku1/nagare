# Oscillator models

## Stuart–Landau oscillator (Hopf normal form)

$$\dot z=(\mu+\mathrm i\omega)z-(\beta+\mathrm i\gamma)\lvert z\rvert^2z,\qquad z\in\mathbb C.$$
In polar form $z=re^{\mathrm i\theta}$: $\dot r=\mu r-\beta r^3$, $\dot\theta=\omega-\gamma r^2$. For $\mu<0$ a stable focus (damped oscillation); for $\mu>0$ a stable limit cycle of radius $\sqrt{\mu/\beta}$. γ gives amplitude-dependent frequency (shear). Generic description of any system near a supercritical Hopf bifurcation, so it is the default "oscillating node".

**Coupled Stuart–Landau network:**
$$\dot z_j=(\mu_j+\mathrm i\omega_j-\lvert z_j\rvert^2)z_j+K\sum_kC_{jk}\big(z_k(t-\tau_{jk})-z_j\big)+\eta_j(t).$$
Used as the "Hopf whole-brain model" for fMRI (`10-whole-brain-models.md`). Behaviors: synchronization, amplitude death, oscillation death, chimera states (coexisting synchronized and incoherent groups).

## Phase reduction

A stable limit-cycle oscillator weakly perturbed by $\epsilon p(t)$ reduces to a phase equation
$$\dot\theta=\omega+\epsilon Z(\theta)\cdot p(t),$$
where $Z(\theta)$ is the **phase response curve (PRC)**: how much a kick at phase θ advances or delays the next cycle. Type I PRCs (non-negative, SNIC neurons) and type II PRCs (biphasic, Hopf neurons) give different synchronization properties: type II neurons synchronize readily through excitation, type I neurons less so (Ermentrout 1996; Hansel, Mato & Meunier 1995).

**Two coupled oscillators** reduce to the phase difference $\phi=\theta_1-\theta_2$: $\dot\phi=\Delta\omega+\epsilon H_{\text{odd}}(\phi)$. Phase locking occurs where $\dot\phi=0$ is stable (Adler equation in the sinusoidal case: locking iff $\lvert\Delta\omega\rvert\le2\epsilon$).

## Kuramoto model

$$\dot\theta_i=\omega_i+\frac KN\sum_{j=1}^N\sin(\theta_j-\theta_i),\qquad Re^{\mathrm i\Psi}=\frac1N\sum_je^{\mathrm i\theta_j}.$$
Mean-field form: $\dot\theta_i=\omega_i+KR\sin(\Psi-\theta_i)$. For Lorentzian frequency distribution with width Δ, synchrony appears at $K_c=2\Delta$ and in the large-N limit $R=\sqrt{1-K_c/K}$ (Kuramoto 1984). The Ott–Antonsen ansatz (2008) gives exact low-dimensional dynamics for $R$.

Extensions: phase lags (Sakaguchi–Kuramoto, $\sin(\theta_j-\theta_i-\alpha)$), delays, network coupling $C_{ij}$, higher harmonics, inertia, adaptive coupling (coupling that learns from phase relations), and frustrated networks with chimeras.

**Measuring synchrony:** order parameter $R$; phase-locking value between two signals $\text{PLV}=\lvert\langle e^{\mathrm i(\phi_1-\phi_2)}\rangle_t\rvert$; metastability as the standard deviation of $R(t)$ over time (Shanahan 2010).

## E–I oscillators: PING and ING

- **PING** (pyramidal–interneuron network gamma): E cells fire, excite I cells, which fire and inhibit E cells; E cells recover as GABA-A inhibition decays. Period ≈ E→I delay + inhibition decay time (~10–25 ms → 40–100 Hz) (Whittington et al. 2000; Börgers & Kopell 2003).
- **ING** (interneuron network gamma): mutually inhibiting interneurons alone, frequency set by inhibitory decay and drive.
- Gamma frequency rises with drive; heterogeneity and noise make it sparse and irregular at the single-cell level while the population oscillates (Brunel & Hakim 1999).

## Central pattern generators

**Half-centre oscillator:** two neurons or populations with mutual inhibition and slow adaptation (or post-inhibitory rebound) alternate. Matsuoka oscillator:
$$\tau\dot x_i=-x_i-\beta v_i-w\,[x_j]_++s,\qquad \tau'\dot v_i=-v_i+[x_i]_+.$$
Chains of coupled CPGs with phase lags produce traveling waves for swimming (lamprey; Cohen, Holmes & Rand 1982) and gaits for walking (Ijspeert 2008).

## Cross-frequency coupling

Phase–amplitude coupling measured by the modulation index (Tort et al. 2010) or mean vector length (Canolty et al. 2006), $\text{MI}=\lvert\langle A_{\text{fast}}(t)\,e^{\mathrm i\phi_{\text{slow}}(t)}\rangle\rvert$. Models: theta-paced gamma via inhibitory interneurons (O-LM and basket cells). Watch for artifacts from non-sinusoidal waveforms.

## Biological clocks

Goodwin oscillator (gene negative feedback with delay) and the Leloup–Goldbeter circadian models; entrainment to light described by phase response curves.
