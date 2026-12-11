# Predictive Processing, the Free Energy Principle, and Active Inference

**Proponents**: Karl Friston (FEP, active inference), Rao & Ballard (predictive coding, 1999), Andy Clark, Jakob Hohwy, Anil Seth, Mark Solms.
**One line**: the brain is a hierarchical generative model that continually predicts its inputs and minimizes precision-weighted prediction error; perception is inference, action is inference that changes the data.

PP is primarily a theory of **brain function**. It becomes a theory of consciousness only with additional claims about *which* inferences are conscious (§6).

## 1. Bayesian perception

Hidden causes $s$, observations $o$. Generative model $p(o, s) = p(o \mid s)\,p(s)$.

$$p(s \mid o) = \frac{p(o \mid s)\, p(s)}{p(o)}$$

Exact posterior is intractable. The brain is hypothesized to approximate it with a recognition density $q(s)$.

## 2. Variational free energy

$$F[q, o] = \mathbb{E}_{q(s)}\big[\ln q(s) - \ln p(o, s)\big]$$

Two decompositions:

$$F = D_{\mathrm{KL}}\big[q(s)\,\|\,p(s \mid o)\big] - \ln p(o) \;\geq\; -\ln p(o)$$

$$F = \underbrace{D_{\mathrm{KL}}\big[q(s)\,\|\,p(s)\big]}_{\text{complexity}} - \underbrace{\mathbb{E}_{q}\big[\ln p(o \mid s)\big]}_{\text{accuracy}}$$

- Minimizing $F$ w.r.t. $q$ → approximate Bayesian inference (perception).
- $F$ upper-bounds **surprisal** $-\ln p(o)$. Minimizing it w.r.t. action keeps the organism in expected (viable) states.
- Same quantity as the negative ELBO in variational autoencoders.

## 3. Hierarchical predictive coding (Gaussian / Laplace approximation)

Levels $i = 0..L$, with $\mu_0 = o$ (sensory data). Level $i{+}1$ predicts level $i$ via $g_i(\mu_{i+1})$.

Prediction error: $\quad \varepsilon_i = \mu_i - g_i(\mu_{i+1})$

Free energy (up to constants):

$$F = \sum_i \tfrac{1}{2}\,\varepsilon_i^{\top} \Pi_i\, \varepsilon_i \;-\; \tfrac{1}{2}\ln\lvert \Pi_i \rvert$$

$\Pi_i = \Sigma_i^{-1}$ is the **precision** (inverse variance) of level $i$.

**Inference** (fast, neural activity) by gradient descent:

$$\dot\mu_i = -\frac{\partial F}{\partial \mu_i} = -\Pi_i \varepsilon_i + \left(\frac{\partial g_{i-1}}{\partial \mu_i}\right)^{\!\top} \Pi_{i-1}\, \varepsilon_{i-1}$$

Each unit balances top-down constraint (its own error) and bottom-up evidence (the error it fails to explain below).

**Learning** (slow, synapses), with $g_i(\mu) = W_i f(\mu)$:

$$\Delta W_{i-1} \propto \Pi_{i-1}\,\varepsilon_{i-1}\, f(\mu_i)^{\top}$$

Local and Hebbian-like: presynaptic activity × postsynaptic error.

**Precision learning**: $\quad \Delta \Sigma_i \propto \varepsilon_i \varepsilon_i^{\top} - \Sigma_i$

Neural mapping (Bastos et al. 2012 canonical microcircuit): deep pyramidal cells carry predictions downward (alpha/beta band); superficial pyramidal cells carry errors upward (gamma band). Precision ≈ postsynaptic gain set by neuromodulators (ACh, NA, DA) and attention.

## 4. Precision weighting and attention

Attention = optimization of precision estimates (Feldman & Friston 2010). High precision on a channel → its errors drive updating more strongly. This is the PP account of:
- Attentional gain effects
- Why expected stimuli are processed with less signal (suppressed error) yet better perceived (sharpened representation)
- Clinical: aberrant precision in psychosis, autism (Lawson et al. 2014), psychedelic "relaxed beliefs" (REBUS; Carhart-Harris & Friston 2019)

## 5. Active inference

Action changes sensations to fulfill predictions:

$$a^* = \arg\min_a F\big(o(a), q\big)$$

Policy selection minimizes **expected free energy** $G$:

$$G(\pi) = \sum_\tau \underbrace{D_{\mathrm{KL}}\big[q(o_\tau \mid \pi)\,\|\,p(o_\tau \mid C)\big]}_{\text{risk}} + \underbrace{\mathbb{E}_{q(s_\tau \mid \pi)}\big[H[p(o_\tau \mid s_\tau)]\big]}_{\text{ambiguity}}$$

Equivalent split: $G = -(\text{pragmatic value}) - (\text{epistemic value / information gain})$. Policies: $q(\pi) = \sigma(-\gamma G(\pi))$.

**Markov blanket**: partition of states into internal $\mu$, external $\eta$, sensory $s$, active $a$ with $\mu \perp \eta \mid (s, a)$. Internal states then appear to parameterize beliefs about external states ("self-evidencing").

## 6. Routes from PP to consciousness

| Proposal | Claim | Who |
|---|---|---|
| Controlled hallucination | Perceptual content = the brain's best top-down hypothesis, reined in by error | Seth, Clark |
| Interoceptive inference / beast machine | Selfhood and emotion = predictions about the body's internal state, in the service of allostasis | Seth 2013, 2021 |
| Counterfactual richness | Perceptual presence scales with how richly the model encodes sensorimotor counterfactuals | Seth 2014 |
| Temporal thickness / depth | Conscious systems have generative models with temporal depth (planning over futures) | Friston; Kirchhoff |
| Felt uncertainty | Consciousness = precision regulation of affect, rooted in brainstem | Solms & Friston 2018 |
| Winning hypothesis in rivalry | Rivalry alternation = switching between posterior modes | Hohwy, Roepstorff & Friston 2008 |

## 7. Evidence

| Finding | Interpretation | Status |
|---|---|---|
| Mismatch negativity (MMN), oddball responses | prediction error signals | [established] phenomenon; [supported] PP interpretation |
| Repetition suppression modulated by expectation (Summerfield et al. 2008) | prediction, not adaptation alone | [supported] |
| Expectation sharpens V1 representations while lowering BOLD (Kok et al. 2012) | prediction + precision | [supported] |
| Prior expectations speed conscious access in CFS | top-down priors shape access | [supported] |
| Extra-classical receptive field effects (end-stopping) | Rao & Ballard 1999 | [supported] |
| Alpha/beta descending, gamma ascending | Bastos et al. 2015; van Kerkoerle et al. 2014 | [supported] |

## 8. Critiques

1. **Too general**: with free priors and precisions, almost any data is fit. FEP is a principle (like least action), not a falsifiable theory.
2. **Not specific to consciousness**: most inference is unconscious. Need an extra criterion.
3. **Dark-room problem**: minimizing surprise predicts seeking dark rooms. Answered by priors favoring characteristic states and epistemic value.
4. **Explicit error neurons** not cleanly found; evidence for distinct prediction vs error populations is mixed.
5. **Precision does double duty** (attention, confidence, neuromodulation, gain), risking unfalsifiability.

## 9. Connections

- **VAEs, diffusion and world models** implement the same variational objective.
- **Kalman filter** is exact predictive coding for linear-Gaussian dynamics: $\hat x_{t|t} = \hat x_{t|t-1} + K_t(o_t - H\hat x_{t|t-1})$; the innovation is the prediction error; $K_t$ is precision-weighted.
- **GNWT**: precision weighting ≈ gating into the workspace; ignition ≈ commitment to a hypothesis.
- **HOT**: confidence estimates are precision estimates over first-order inference.
