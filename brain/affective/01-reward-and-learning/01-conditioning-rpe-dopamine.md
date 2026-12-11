# Conditioning, reward prediction error, dopamine

## 1. Pavlov [V]

**Signals.** Conditioned reflexes turn "remote signs (signals) of objects" into triggers of preparatory action. Animals use "distant and even accidental characteristics of objects" to find food and avoid danger (`raw/pavlov-1928-...`:2686–2694). Learning makes **predictive cues** carry value.

**Extinction.** The disappearance of a reflex when it goes unreinforced. The translator notes the phenomenon "was later called extinction of the conditioned reflex" (:3386–3388). Extinction is new inhibitory learning, not erasure: there is spontaneous recovery and renewal (Bouton 2004).

## 2. Rescorla–Wagner (1972) [K]

$$\Delta V_i = \alpha_i \beta \Big(\lambda - \sum_{j \in \text{present}} V_j\Big)$$

**Learning is driven by prediction error, not contiguity.** This explains:
- **blocking** (Kamin 1969): a cue already predicting the outcome blocks learning about a new cue;
- overshadowing;
- conditioned inhibition.

**Fails:** latent inhibition, which needs attention models (Mackintosh 1975; Pearce & Hall 1980, where the attention α tracks |δ|).

## 3. Temporal difference learning [K]

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t), \qquad V(s_t) \leftarrow V(s_t) + \alpha \delta_t$$

(Sutton 1988; Sutton & Barto 1998.)

**Dopamine RPE** (Schultz, Dayan & Montague 1997). Midbrain DA neurons:
- fire to an unexpected reward;
- shift their firing to the CS after learning;
- dip when an expected reward is omitted.

Causal tests: optogenetic DA stimulation acts as an RPE, causing unblocking (Steinberg et al. 2013).

**Extensions:**
- **Distributional RL** (Dabney et al. 2020): DA neurons have diverse optimism levels and encode a *distribution* of returns.
- **Ramping DA** (Howe et al. 2013): value or RPE under state uncertainty [DEBATED].
- **Successor representation** and model-based contributions to DA (Gershman 2018; Sadacca et al. 2016).
- **Action prediction errors** in the tail of the striatum (Greenstreet et al. 2022).

## 4. The dopamine debates [K]

| View | Claim | Key evidence |
|---|---|---|
| RPE (learning) | phasic DA = δ | Schultz; optogenetic unblocking |
| Incentive salience ("wanting") | DA attributes motivational salience, not hedonic "liking" | DA-depleted rats still "like" sucrose but don't work for it (Berridge & Robinson 1998) |
| Vigor / opportunity cost | **tonic** DA = average reward rate → response vigour | Niv, Daw, Joel & Dayan 2007; Hamid et al. 2016 |
| Salience / novelty | some DA neurons respond to salient non-rewards | Bromberg-Martin, Matsumoto & Hikosaka 2010 |
| Causal learning (ANCCR) | DA signals retrospective causal associations | Jeong et al. 2022 [DEBATED] |

**Synthesis:** phasic DA ≈ RPE for learning; tonic DA ≈ the reward rate, governing vigour and the cost of time.

## 5. Habits vs goals [K]

- **Model-free vs model-based control** (Daw, Niv & Dayan 2005): arbitration by relative uncertainty. The two-step task measures it (Daw et al. 2011).
- **Devaluation:** goal-directed actions are sensitive to outcome value; habits are not (Dickinson 1985). Dorsomedial vs dorsolateral striatum.
- **Compulsivity** as habit–goal imbalance (Gillan et al. 2016): see `../../computational-psychiatry/`.

## Summary of principles

1. Learning is driven by prediction error, not contiguity (blocking).
2. Predictive cues acquire value and become signals that trigger preparation (Pavlov).
3. Phasic DA carries a TD error; tonic DA carries the average reward rate (the opportunity cost of time).
4. "Wanting" (incentive salience) dissociates from "liking."
5. Extinction is new learning that masks the old, not erasure.
6. Control is arbitrated between habit (cached values) and goal-directed (model-based) systems.
