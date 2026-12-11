# Neuromodulators, value of control, decision science

All [K].

## 1. Neuromodulator roles

**Doya (2002), a computational hypothesis:**

| Modulator | RL parameter | Function |
|---|---|---|
| Dopamine | δ (TD error) | value learning; tonic: reward rate / vigour |
| Serotonin | γ (discount factor) | patience, temporal horizon; also aversive prediction and behavioural inhibition (Dayan & Huys 2009); waiting for delayed rewards (Miyazaki et al. 2014: optogenetic 5-HT increases waiting) |
| Noradrenaline | β (inverse temperature: exploration vs exploitation) | LC phasic vs tonic modes (Aston-Jones & Cohen 2005, adaptive gain): phasic = exploitation and task focus; tonic = exploration and disengagement |
| Acetylcholine | α (learning rate) / expected uncertainty | gates the weight of bottom-up vs top-down information |

**Yu & Dayan (2005):**
- ACh signals **expected uncertainty** (known unreliability of cues);
- NE signals **unexpected uncertainty** (a context change, so beliefs should be reset).

**Network reset** (Bouret & Sara 2005): a phasic NE burst "resets" networks to allow reorganization. This is a **release** signal.

## 2. Expected value of control (EVC)

**Shenhav, Botvinick & Cohen (2013).** Control signals (identity and intensity) are chosen to maximize

$$\mathrm{EVC}(s, c) = \sum_i P(o_i \mid s, c)\, V(o_i) - \mathrm{Cost}(c)$$

where control is costly. The dorsal ACC computes EVC and specifies control.

**Effort and opportunity cost** (Kurzban et al. 2013): mental effort signals the opportunity cost of using limited resources on the current task.

**WM gating as RL:**
- PBWM (O'Reilly & Frank 2006): the basal ganglia learn *when to update* PFC working memory through DA-trained Go/NoGo gating of stripes. The gate policy is learned by reward.
- Value of information: holding or seeking information has value (Gottlieb et al. 2013; Bromberg-Martin & Hikosaka 2009: DA neurons respond to *advance information*).

## 3. Decision science

- **Prospect theory** (Kahneman & Tversky 1979; Tversky & Kahneman 1992):
  - the value function v(x) is concave for gains and convex for losses;
  - loss aversion λ ≈ 2;
  - probability weighting is an inverse S.
- **Discounting:** hyperbolic, V = A/(1 + kD) (Mazur 1987; Ainslie). This gives preference reversals.
- **Rational inattention** (Sims 2003): attention is a channel with limited capacity; a mutual-information cost.
- **Drift-diffusion for value** (aDDM): see `../../psychophysics/02`.

## 4. Valuation and relevance

- **Relevance appraisal** (Scherer): the first stage of emotional evaluation asks whether an event matters to my goals.
- **Salience network** (Seeley et al. 2007; anterior insula + dACC): detects behaviourally relevant events and switches between the default-mode and executive networks.
- **Amygdala:** relevance detection, not just fear (Sander, Grafman & Zalla 2003).

## Summary of principles

1. Neuromodulators set global learning and decision parameters (δ, γ, β, α), not content.
2. Expected and unexpected uncertainty are signalled separately. Unexpected uncertainty triggers a reset (release).
3. Control is allocated by its expected value net of cost.
4. When to update working memory can itself be learned by reward (PBWM). Gating is a learned policy.
5. Relevance (does this matter to my goals?) is the first appraisal and has dedicated detectors (salience network, amygdala).
6. Information itself has value; organisms pay for advance information.
