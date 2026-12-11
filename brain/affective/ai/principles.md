# Phase B: computational principles from affective and decision science

The roadmap's question: **where does ρ, the signal that "this is needed," come from?** Affective science answers: from **value**, meaning predicted future reward, cost and goal relevance. Surprise doesn't supply it.

| # | Principle | Evidence | Consequence for the design |
|---|---|---|---|
| AF1 | **Relevance = predicted contribution to future value** | appraisal (relevance first); EVC; the value of information | define ρ(item) ≈ E[future return \| hold item] − E[return \| not held] − cost. This is a learnable value-of-holding signal |
| AF2 | **When to update WM is a reward-learned gating policy** | PBWM (BG Go/NoGo on PFC stripes, DA-trained) | train the HPM entry gate e with an RL signal (or its supervised surrogate). This gives a principled training route for ρ |
| AF3 | **Phasic RPE drives learning; it is not a hold signal** | Schultz; RW blocking | the S write may be δ-modulated (the write gate η(m) ∝ \|δ\|). Holding should not be δ-driven (this restates P2 in RL terms) |
| AF4 | **Tonic value (average reward rate) sets vigour and the cost of time** | Niv et al. 2007 | a global tonic modulator scales the think budget or speed (links to PP6, the boundary) |
| AF5 | **Unexpected uncertainty → reset (release)** | Yu & Dayan NE; network reset | the release r of slots should be triggered by a context-change signal (unexpected uncertainty), not by ordinary surprise |
| AF6 | **Expected uncertainty → down-weight unreliable input** | ACh | the entry gate should weight input by reliability (links to PP9 cue combination) |
| AF7 | **Exploration vs exploitation is a global gain parameter** | LC adaptive gain | modulators m can implement a gain that switches between focused holding (phasic) and open sampling (tonic) |
| AF8 | **Discounting (γ) sets the temporal horizon of relevance** | 5-HT and patience | ρ's horizon is a parameter: short γ gives neglect of later-needed items (as in C4 / CB6 future-need tasks) |
| AF9 | **Wanting ≠ liking: salience for action is separate from hedonic value** | Berridge | separate "attend/hold" salience from outcome value; ρ is wanting-like (action-guiding) |
| AF10 | **Information has intrinsic value** | advance-information preference | ρ should value items that reduce uncertainty about future decisions (an info-gain term), consistent with Goldilocks (DP9) |
| AF11 | **Habit vs goal arbitration by uncertainty** | Daw et al. 2005 | S-driven cached responses vs slot-driven goal use; arbitration ↔ A-not-B/DCCS competition |
| AF12 | **Extinction is new inhibitory learning, not erasure** | Bouton | releasing a slot doesn't erase S; old bindings can resurface (re-intrusion: NP7 recurrent perseveration) |

## Neuromodulator → Nagare modulator map (roadmap item)

| Biological | Role | Nagare / HPM counterpart | Status in RDM-01 |
|---|---|---|---|
| Phasic DA | δ, learning | gate on the S write η(m) | partly: m uses ε² (surprise), not δ |
| Tonic DA | average reward rate, vigour | think-budget or step-size scaling | absent |
| 5-HT | γ, horizon, patience | horizon of ρ | absent |
| NE phasic / tonic | gain, reset | slot release r on unexpected uncertainty; global gain | partly: the gain exp(w_g(abar − a*)) is homeostatic, not a reset |
| ACh | expected uncertainty, learning rate, bottom-up weight | input reliability weighting at entry | absent |
