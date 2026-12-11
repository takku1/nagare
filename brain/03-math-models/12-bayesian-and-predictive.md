# Bayesian, predictive and decision models

## Bayesian observer models

Posterior $p(s\mid x)\propto p(x\mid s)\,p(s)$; decision by minimizing expected loss.

**Gaussian cue combination** (Ernst & Banks 2002): two cues with variances $\sigma_1^2,\sigma_2^2$:
$$\hat s=w_1x_1+w_2x_2,\quad w_i=\frac{1/\sigma_i^2}{1/\sigma_1^2+1/\sigma_2^2},\quad \sigma_{\text{comb}}^2=\Big(\frac1{\sigma_1^2}+\frac1{\sigma_2^2}\Big)^{-1}.$$

**Prior–likelihood integration** in sensorimotor learning (Körding & Wolpert 2004); the slow-speed prior explains motion illusions (Weiss, Simoncelli & Adelson 2002).

**Causal inference** (Körding et al. 2007): decide whether two signals share a cause before combining them (ventriloquism effect).

**Neural implementations:**
- **Probabilistic population codes** (Ma et al. 2006): with Poisson-like variability, log posterior is linear in spike counts, so adding population activity implements cue combination.
- **Sampling hypothesis:** neural variability represents samples from the posterior (Fiser et al. 2010; Orbán et al. 2016).

## Kalman filter

Linear-Gaussian state estimation, a model of perception and motor state estimation:
$$\hat x_{t\mid t}=\hat x_{t\mid t-1}+K_t\big(y_t-H\hat x_{t\mid t-1}\big),\qquad K_t=P_{t\mid t-1}H^\top(HP_{t\mid t-1}H^\top+R)^{-1}.$$
The term in brackets is the prediction error; the gain $K$ weights it by relative uncertainty.

## Predictive coding

**Rao & Ballard (1999):** hierarchical generative model $x\approx f(Ur)$. Each level sends predictions down; errors $\epsilon=x-f(Ur)$ go up. Inference and learning by gradient descent on squared error:
$$\dot r=\eta\big(U^\top\epsilon_{\text{below}}-\epsilon_{\text{own}}\big),\qquad \Delta U\propto\epsilon\,r^\top.$$
Reproduces end-stopping and extra-classical receptive field effects in V1.

**Precision weighting:** errors are weighted by their inverse variance (precision) Π, $\tilde\epsilon=\Pi\,\epsilon$; attention is proposed to be precision optimization, implemented by neuromodulatory gain (Feldman & Friston 2010).

**Predictive coding approximates backprop** under certain conditions (Whittington & Bogacz 2017; Millidge, Tschantz & Buckley 2022).

## Free energy and active inference (Friston)

Variational free energy for observations $o$, hidden states $s$, approximate posterior $q(s)$:
$$F=\mathbb E_q[\ln q(s)-\ln p(o,s)]=D_{\text{KL}}[q(s)\,\Vert\,p(s\mid o)]-\ln p(o)\ \ge-\ln p(o).$$
Perception minimizes $F$ over $q$; learning over model parameters; action over observations. Policies π are scored by **expected free energy**:
$$G(\pi)=\underbrace{-\mathbb E_{\tilde q}[\ln p(o\mid C)]}_{\text{pragmatic (reward)}}\ \underbrace{-\ \mathbb E_{\tilde q}\big[D_{\text{KL}}[q(s\mid o,\pi)\Vert q(s\mid\pi)]\big]}_{\text{epistemic (information gain)}},\qquad p(\pi)=\sigma(-\gamma G).$$
Discrete-state implementations use POMDP generative models (A: likelihood, B: transitions, C: preferences, D: initial state); `pymdp` is a standard library. See Parr, Pezzulo & Friston (2022).

## Decision models

**Drift–diffusion model** (Ratcliff 1978):
$$dx=v\,dt+s\,dW,\quad \text{choose A at }x=+a,\ \text{B at }x=-a\ (\text{or }0,a\text{ with start }z).$$
Closed forms for accuracy and mean RT: $P(\text{correct})=\frac1{1+e^{-2va/s^2}}$ (unbiased start). Equivalent to the sequential probability ratio test, optimal for fixed accuracy. Parameters: drift $v$ (evidence quality), boundary $a$ (caution), non-decision time, start bias $z$. Fitting packages: HDDM, PyDDM.

**Variants:** urgency signals or collapsing bounds (Cisek, Puskas & El-Murr 2009), leaky competing accumulators (Usher & McClelland 2001), race models, linear ballistic accumulator (Brown & Heathcote 2008).

**Neural correlates:** ramping activity in LIP and FEF to a fixed level before saccadic choices (Shadlen & Newsome 2001; Gold & Shadlen 2007); attractor implementations in recurrent spiking networks (Wang 2002).

## Signal detection theory

Sensitivity $d'=\frac{\mu_S-\mu_N}{\sigma}$ and criterion $c$, separating perceptual sensitivity from response bias; ROC curves; ideal observers as performance benchmarks.

## Optimal feedback control

Minimize $J=\mathbb E\big[\sum_t(x_t^\top Qx_t+u_t^\top Ru_t)\big]$ with linear dynamics and noise: the LQG solution combines a Kalman filter with a linear feedback law, and explains task-dependent motor corrections (Todorov & Jordan 2002).

## Normative vs mechanistic

Bayesian and free-energy models are normative ("what would be optimal?"); they predict behavior well, but neural implementation remains open, and almost any behavior can be fit with flexible enough priors and costs. Constrain them with independent measurements of priors and noise.
