# Information Theory Primer

The mathematical toolkit behind integration, complexity and causal measures. Discrete variables unless stated; $\log$ base 2 gives bits.

## 1. Entropy family

| Quantity | Formula | Meaning |
|---|---|---|
| Entropy | $H(X) = -\sum_x p(x)\log p(x)$ | uncertainty / repertoire size |
| Joint | $H(X,Y) = -\sum p(x,y)\log p(x,y)$ | |
| Conditional | $H(X\mid Y) = H(X,Y) - H(Y)$ | remaining uncertainty given $Y$ |
| Mutual information | $I(X;Y) = H(X) + H(Y) - H(X,Y)$ | shared information; $=0$ iff independent |
| Conditional MI | $I(X;Y\mid Z) = H(X\mid Z) - H(X\mid Y,Z)$ | |
| KL divergence | $D_{\mathrm{KL}}(p\|q) = \sum p \log \frac{p}{q}$ | inefficiency of coding $p$ with $q$; $\ge 0$; asymmetric |
| Cross-entropy | $H(p,q) = H(p) + D_{\mathrm{KL}}(p\|q)$ | |

$I(X;Y) = D_{\mathrm{KL}}\big(p(x,y)\,\|\,p(x)p(y)\big)$.

**Gaussian forms** (continuous, nats): for $X \sim \mathcal{N}(\mu, \Sigma)$ in $d$ dims,

$$h(X) = \tfrac{1}{2}\ln\big((2\pi e)^d \det\Sigma\big), \qquad I(X;Y) = \tfrac{1}{2}\ln\frac{\det\Sigma_X \det\Sigma_Y}{\det\Sigma_{XY}}$$

## 2. Multivariate dependence

**Multi-information / total correlation** (integration, in Tononi-Sporns-Edelman terminology):

$$I(X_1,\dots,X_n) = \sum_i H(X_i) - H(X_1,\dots,X_n)$$

**Dual total correlation** (binding information):

$$B(X) = H(X) - \sum_i H(X_i \mid X_{-i})$$

**O-information** (Rosas et al. 2019): $\Omega(X) = I(X) - B(X)$. $\Omega > 0$: redundancy-dominated. $\Omega < 0$: synergy-dominated.

## 3. Directed information flow

**Transfer entropy** (Schreiber 2000), from $Y$ to $X$, with history lengths $k, l$:

$$T_{Y\to X} = \sum p\big(x_{t+1}, x_t^{(k)}, y_t^{(l)}\big)\log\frac{p\big(x_{t+1}\mid x_t^{(k)}, y_t^{(l)}\big)}{p\big(x_{t+1}\mid x_t^{(k)}\big)} = I\big(X_{t+1}; Y_t^{(l)} \mid X_t^{(k)}\big)$$

**Granger causality** (linear autoregressive): compare residual variances of restricted (past of $X$ only) vs full (past of $X$ and $Y$) models:

$$\mathcal{F}_{Y\to X} = \ln\frac{\operatorname{var}(\varepsilon_{\text{restricted}})}{\operatorname{var}(\varepsilon_{\text{full}})}$$

For Gaussian processes, $\mathcal{F}_{Y\to X} = 2\,T_{Y\to X}$ in nats (Barnett, Barrett & Seth 2009).

Both are **observational** (predictive), not interventional. They measure information flow, not causation in Pearl's sense.

## 4. Interventional measures

**do-operator** (Pearl): $p(y \mid do(x))$ — set $X$ to $x$ by intervention, breaking incoming arrows.

**Effective information** (Tononi & Sporns 2003; Hoel et al. 2013): inject maximum-entropy interventions on the inputs and measure the mutual information with outputs:

$$\mathrm{EI} = I\big(X_t; X_{t+1}\big)\Big|_{\,do(X_t \sim \text{Uniform})}$$

For a TPM with rows $W_i^{\text{out}}$:

$$\mathrm{EI} = H\big(\langle W^{\text{out}}\rangle\big) - \big\langle H(W_i^{\text{out}})\big\rangle = \text{determinism} - \text{degeneracy (both scaled)}$$

**Causal emergence**: EI of a coarse-grained macro TPM exceeds that of the micro TPM.

## 5. Partial information decomposition (PID)

Williams & Beer (2010). For sources $X_1, X_2$ and target $Y$:

$$I(X_1, X_2; Y) = \underbrace{R}_{\text{redundant}} + \underbrace{U_1 + U_2}_{\text{unique}} + \underbrace{S}_{\text{synergistic}}$$

with $I(X_1;Y) = R + U_1$, $I(X_2;Y) = R + U_2$.

- Three equations, four unknowns: a redundancy measure must be chosen ($I_{\min}$, $I_{\text{BROJA}}$, $I_{\text{MMI}}$, $I_{\text{ccs}}$, …). Results depend on the choice.
- **XOR** is pure synergy: $Y = X_1 \oplus X_2$, $I(X_i;Y)=0$, $I(X_1,X_2;Y)=1$ bit.
- **Integrated Information Decomposition (ΦID)** (Mediano et al. 2019/2021) extends PID to multiple sources *and* targets across time, decomposing $I(X_t; X_{t+1})$ into 16 atoms (e.g., synergy→synergy, redundancy→redundancy).

## 6. Information geometry

Treat a parametric family $\{p_\theta\}$ as a Riemannian manifold.

**Fisher information metric**:

$$g_{ij}(\theta) = \mathbb{E}_{p_\theta}\!\left[\frac{\partial \log p_\theta}{\partial\theta_i}\,\frac{\partial \log p_\theta}{\partial\theta_j}\right]$$

- Local KL: $D_{\mathrm{KL}}(p_\theta \| p_{\theta + d\theta}) \approx \tfrac{1}{2}\, d\theta^\top g(\theta)\, d\theta$.
- Cramér–Rao: $\operatorname{Cov}(\hat\theta) \succeq g(\theta)^{-1}$.
- **Dually flat** structure for exponential families: e-coordinates (natural $\theta$) and m-coordinates (expectations $\eta$).
- **Pythagorean theorem**: for an e-flat submanifold $M$ and $p$ outside it, the m-projection $q^* = \arg\min_{q\in M} D_{\mathrm{KL}}(p\|q)$ satisfies $D(p\|r) = D(p\|q^*) + D(q^*\|r)$ for all $r \in M$.
- **Hierarchical decomposition** (Amari 2001): multi-information splits orthogonally into contributions of pairwise, triple-wise, … interactions.

Use in consciousness science: Φ_G (geometric integrated information) = KL from the full model to its m-projection onto the manifold where cross-partition causal links are cut. See `02/§3`.

**Natural gradient**: $\tilde\nabla F = g^{-1}\nabla F$; steepest descent in distribution space. Relevant to learning rules and to FEP formulations on statistical manifolds.

## 7. Estimation pitfalls

- Plug-in entropy estimators are biased downward for small samples; use Miller-Madow, NSB, or Kraskov k-NN (KSG) for continuous MI.
- Binarization and bin choice change results.
- Volume conduction in EEG/MEG inflates zero-lag dependence; use source reconstruction, lagged measures, or imaginary coherency.
- Multiple comparisons and surrogate testing (phase randomization, time shifts) are required for significance.
