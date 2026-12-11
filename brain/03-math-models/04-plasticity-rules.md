# Plasticity rules

Notation: presynaptic activity $x_j$, postsynaptic $y_i$, weight $w_{ij}$, learning rate η.

## Hebbian family

**Plain Hebb:** $\Delta w_{ij}=\eta\,y_ix_j$. Unstable: weights grow without bound.

**Covariance rule** (Sejnowski 1977): $\Delta w_{ij}=\eta(y_i-\bar y_i)(x_j-\bar x_j)$. Allows depression.

**Oja's rule** (1982): $\Delta w=\eta\,y(x-yw)$. Weight norm converges to 1 and $w$ converges to the first principal component of the input. Sanger's generalized rule extracts several components.

**BCM rule** (Bienenstock, Cooper & Munro 1982):
$$\Delta w_j=\eta\,x_j\,\phi(y,\theta_M),\quad \phi(y,\theta_M)=y(y-\theta_M),\quad \theta_M=\langle y^2\rangle.$$
Below the threshold → LTD, above → LTP; the **sliding threshold** rises with average activity (metaplasticity), giving stability and selectivity. Explains ocular dominance plasticity.

**Competitive learning / normalization:** after each update rescale $w_i\leftarrow w_i/\lVert w_i\rVert$ or $\sum_jw_{ij}=$ const (synaptic normalization, as in the SORN model; Lazar, Pipa & Triesch 2009 [V]).

## Spike-timing-dependent plasticity

**Pair-based STDP** with $\Delta t=t_{\text{post}}-t_{\text{pre}}$:
$$\Delta w=\begin{cases}A_+e^{-\Delta t/\tau_+}&\Delta t>0\\-A_-e^{\Delta t/\tau_-}&\Delta t<0\end{cases},\qquad \tau_\pm\approx20\text{ ms}.$$
Online implementation with traces: $\dot{\bar x}_j=-\bar x_j/\tau_++\sum\delta(t-t_j^f)$, $\dot{\bar y}_i=-\bar y_i/\tau_-+\sum\delta(t-t_i^f)$; at a post spike $\Delta w=A_+\bar x_j$, at a pre spike $\Delta w=-A_-\bar y_i$.

**Triplet STDP** (Pfister & Gerstner 2006) adds a second, slower post trace, capturing frequency dependence and mapping onto BCM.

**Voltage-based STDP** (Clopath et al. 2010): LTP depends on presynaptic trace × filtered postsynaptic voltage above thresholds; reproduces many protocols.

**Calcium-based models** (Shouval, Bear & Cooper 2002; Graupner & Brunel 2012): $w$ follows postsynaptic Ca²⁺ crossing LTD and LTP thresholds.

## Three-factor rules (neuromodulated plasticity)

Coincidence creates an eligibility trace; a third signal $M(t)$ (reward, surprise, novelty, error) turns it into a weight change (Frémaux & Gerstner 2016; Gerstner et al. 2018 [K]):
$$\tau_e\dot e_{ij}=-e_{ij}+f(\text{pre}_j)\,g(\text{post}_i),\qquad \dot w_{ij}=\eta\,M(t)\,e_{ij}.$$
Eligibility traces last seconds in biology (dopamine-gated striatal and cortical plasticity), bridging the delay between action and reward.

**Reward-modulated STDP (R-STDP)** (Izhikevich 2007; Florian 2007): $e$ accumulates STDP; $M=r-\bar r$ or a TD error.

**REINFORCE / node perturbation:** $\Delta w_{ij}=\eta(R-\bar R)\,\xi_i\,x_j$ where $\xi_i$ is injected noise; an unbiased gradient estimator, slow in large networks.

**e-prop** (Bellec et al. 2020): for RNNs, $\Delta w_{ij}=\eta\sum_tL_i^t\,\bar e_{ij}^t$, with local eligibility $e_{ij}^t$ computed forward in time and a learning signal $L_i^t$ (broadcast error projected by random or learned feedback). Approximates BPTT with online, local quantities.

**Behavioral-timescale plasticity (BTSP)** (Bittner et al. 2017; Milstein et al. 2021): a dendritic plateau potential potentiates inputs active within a seconds-wide asymmetric window; forms place fields in one trial.

## Homeostatic rules

**Synaptic scaling** (Turrigiano et al. 1998):
$$\tau_s\dot w_{ij}=w_{ij}\,(r^\star-r_i)\quad\text{(multiplicative, preserves relative weights)}.$$

**Intrinsic plasticity** (Triesch 2005): adapt gain $a$ and bias $b$ of $y=f(ax+b)$ so the output distribution approaches an exponential with target mean (maximum entropy under a mean-rate constraint).

**Threshold adaptation:** $\tau_\theta\dot\theta_i=y_i-r^\star$.

**Inhibitory plasticity** (Vogels et al. 2011): $\Delta w^{\text{inh}}_{ij}=\eta(\bar x_j\bar y_i-\rho_0\bar x_j)$ at inhibitory synapses, driving each excitatory cell to target rate $\rho_0$ and producing detailed E/I balance.

**Stability caveat:** homeostasis must act fast enough relative to Hebbian growth; with realistic (slow) scaling, networks still blow up unless faster compensatory processes exist (Zenke, Gerstner & Ganguli 2017).

## Structural plasticity

Synapses appear and disappear stochastically; formation rate depends on activity and distance, elimination on weakness. In ML: DEEP R (Bellec et al. 2018) samples connectivity under a fixed number of connections; SET (Mocanu et al. 2018) prunes smallest weights and regrows randomly; RigL (Evci et al. 2020) regrows by gradient magnitude.

## Consolidation and stability of memories

- **Synaptic tagging and capture** (Frey & Morris 1997; models by Clopath et al. 2008).
- **Cascade models** (Fusi, Drew & Abbott 2005): each synapse has a chain of states with decreasing plasticity, giving power-law forgetting and better memory capacity.
- **Benna–Fusi model** (2016): coupled variables with geometrically increasing timescales.
- **ML analogues:** elastic weight consolidation $\mathcal L+\frac\lambda2\sum_iF_i(\theta_i-\theta_i^\star)^2$ (Kirkpatrick et al. 2017), synaptic intelligence (Zenke, Poole & Ganguli 2017).

## Plasticity of plasticity in ML

- **Differentiable plasticity** (Miconi et al. 2018): $y=\sigma\big((W+\alpha\odot\text{Hebb})x\big)$, $\text{Hebb}\leftarrow(1-\eta)\text{Hebb}+\eta\,yx^\top$, with $W,\alpha,\eta$ learned by backprop.
- **Backpropamine** (Miconi et al. 2019 [V]): the network outputs its own modulatory signal $M(t)$ that gates the Hebbian update: neuromodulated plasticity trained end to end; neuromodulated plastic LSTMs beat parameter-matched LSTMs on language modeling.
- **Meta-learned plasticity rules** (Confavreux et al. 2020; Najarro & Risi 2020).
