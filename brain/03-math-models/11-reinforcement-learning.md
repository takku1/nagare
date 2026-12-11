# Reinforcement learning models

## Rescorla–Wagner (1972)

Pavlovian learning by prediction error:
$$V_{t+1}=V_t+\alpha\,(r_t-V_t),\qquad \text{for several cues: }\Delta V_i=\alpha_i\beta\Big(\lambda-\sum_jV_j\Big).$$
Explains blocking (a predicted outcome teaches nothing new) and overshadowing. Fails on timing within a trial and on second-order conditioning.

## Temporal-difference learning (Sutton 1988)

$$\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),\qquad V(s_t)\leftarrow V(s_t)+\alpha\,\delta_t.$$
**TD(λ)** with eligibility traces $e_t(s)=\gamma\lambda e_{t-1}(s)+\mathbb 1[s_t=s]$, $V\leftarrow V+\alpha\delta_te_t$, propagates credit back over many steps.

**Dopamine as δ** (Schultz, Dayan & Montague 1997): before learning, dopamine bursts at reward; after learning, the burst moves to the predicting cue, and omission of an expected reward causes a dip at the expected time. Optogenetic manipulation of dopamine causally drives learning consistent with δ (Steinberg et al. 2013) [LIT].

## Control: Q-learning and actor–critic

- **Q-learning:** $Q(s,a)\leftarrow Q(s,a)+\alpha\big[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\big]$. **SARSA** uses the action actually taken.
- **Action selection:** softmax $p(a)\propto e^{\beta Q(s,a)}$ with inverse temperature β (exploration vs exploitation; proposed to be set by noradrenaline).
- **Actor–critic:** a critic learns $V(s)$ from δ; an actor updates its policy preferences $p(s,a)\leftarrow p(s,a)+\alpha_p\delta$. Mapping: ventral striatum as critic, dorsal striatum as actor (Joel, Niv & Ruppin 2002; O'Doherty et al. 2004).

## Model-based vs model-free

- **Model-free:** cached values updated by δ (habits).
- **Model-based:** learn transitions $T(s'\mid s,a)$ and rewards, then plan (goal-directed).
- **Arbitration** by relative uncertainty (Daw, Niv & Dayan 2005). The two-step task distinguishes them in humans (Daw et al. 2011).

## Successor representation (Dayan 1993)

$$M(s,s')=\mathbb E\Big[\sum_t\gamma^t\mathbb 1[s_t=s']\,\Big|\,s_0=s\Big],\qquad V(s)=\sum_{s'}M(s,s')R(s').$$
Learned by TD on $M$ itself. Between model-free and model-based: fast revaluation when rewards change, slow when transitions change, matching human behavior (Momennejad et al. 2017). Place fields resemble rows of $M$ and grid cells resemble its eigenvectors (Stachenfeld, Botvinick & Gershman 2017).

## Distributional RL

Learn the full return distribution, e.g. a set of value predictors with asymmetric learning rates $\alpha^+_i,\alpha^-_i$ converging to different expectiles. Dopamine neurons show the predicted diversity of asymmetries (Dabney et al. 2020) [LIT].

## Average reward and vigor

With average reward rate $\bar r$, the TD error is $\delta=r-\bar r+V(s')-V(s)$. The opportunity cost of time is $\bar r$, so higher tonic dopamine (≈ $\bar r$) should speed responses (Niv et al. 2007).

## Exploration and uncertainty

Directed exploration via uncertainty bonuses (UCB), random exploration via softmax temperature, Thompson sampling. Humans use both directed and random exploration (Wilson et al. 2014).

## Hierarchical and meta-RL

- **Options framework:** temporally extended actions (Sutton, Precup & Singh 1999); hierarchical RL in prefrontal–basal ganglia loops (Botvinick, Niv & Barto 2009).
- **Meta-RL:** a recurrent network trained by dopamine-like RL across tasks learns a fast within-episode RL algorithm in its activity; proposed model of prefrontal cortex (Wang et al. 2018).

## Homeostatic RL

Reward defined as reduction in drive, $r_t=D(H_t)-D(H_{t+1})$, with $D$ a distance from the internal set point (Keramati & Gutkin 2014). Unifies reward seeking with physiological stability.

## Model fitting in practice

Fit α, β, γ per subject by maximum likelihood or hierarchical Bayes on trial-by-trial choices; compare models by BIC or cross-validated likelihood; regress trial-by-trial δ against fMRI or dopamine signals (model-based analysis; O'Doherty, Hampton & Kim 2007).
