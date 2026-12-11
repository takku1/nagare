# Learning, skill and transfer

## 1. Association

- **Paired associates** (Calkins 1896). Calkins showed pairs of colours and numerals, then tested numeral recall to each colour. Recall improved with **frequency** of pairing more than with recency or vividness. Calkins listed the classical factors:

  > *"frequency, recency, vividness or impressiveness, and primacy"* (`raw/calkins-1896-association.txt`:569)

  [V]
- **Rescorla–Wagner** (1972). On each trial, every present cue $X$ changes by $\Delta V_X = \alpha_X\,\beta\,(\lambda - \sum_{k\in\text{present}} V_k)$. Learning is driven by the *shared* prediction error. This explains **blocking** (Kamin 1969), overshadowing and conditioned inhibition. It does not explain latent inhibition or recovery from blocking without extensions (Pearce–Hall attention, Mackintosh). [K]
- **Temporal-difference learning** (Sutton & Barto) extends Rescorla–Wagner across time within a trial; see `../03-math-models/11`. [K]

## 2. Practice

**Power law of practice** (Newell & Rosenbloom 1981):

$$T(N) = A + B\,N^{-\beta}$$

This holds for averaged data across many skills. In individual data an exponential $T = A + Be^{-\alpha N}$ often fits better, and power curves can arise from averaging exponentials (Heathcote, Brown & Mewhort 2000). [K]

**Instance theory of automaticity** (Logan 1988). Each practice trial stores an instance. A response is produced by a race between the algorithm and all stored instances, and the first finisher wins. The minimum of $N$ i.i.d. Weibull finishing times gives both mean and SD falling as a power function of $N$ with the same exponent, which is confirmed. Automaticity is the move from computing an answer to retrieving it. [K]

**Automatic vs controlled processing** (Shiffrin & Schneider 1977). With **consistent mapping** (targets are never distractors), search becomes parallel and effortless with practice. With **varied mapping** it stays serial and effortful. Automatic processes are hard to suppress afterwards. [K]

**Stages of skill** (Fitts & Posner 1967): cognitive → associative → autonomous. **ACT\*** (Anderson 1982): declarative knowledge is *compiled* into productions. [K]

## 3. Transfer

- **Identical elements** (Thorndike & Woodworth 1901). Training on estimating areas of one shape improved others only partly:

  > *"spread of practice occurs only where identical elements are concerned in the influencing and influenced function"* (`raw/thorndike-woodworth-1901-transfer.txt`:144–145)

  This ended the "formal discipline" view that training a faculty transfers generally. [V]
- **Modern version** (Singley & Anderson 1989). Transfer is proportional to shared production rules. [K]
- **Near vs far transfer** (Barnett & Ceci 2002 taxonomy). Far transfer is rare. Brain training improves the trained tasks and close variants, with little far transfer (Simons et al. 2016; Melby-Lervåg et al. 2016). [K]
- **Desirable difficulties** (Bjork 1994). Spacing, interleaving, variability and testing slow learning but improve retention and transfer. Learning and performance can dissociate. [K]
- **Contextual interference** (Shea & Morgan 1979). Interleaved practice is worse during acquisition and better at retention. [K]

## 4. Learning to learn

- **Learning sets** (Harlow 1949). Monkeys solving many discrimination problems come to solve new ones in a single trial: "win-stay, lose-shift." This is acquisition of the *structure* of a task family. [K]
- **Meta-learning** of this kind has a computational account as recurrent networks trained across task distributions that implement a learning algorithm in their activity (Wang et al. 2018, prefrontal cortex as a meta-RL system). [K]

## Summary of principles

1. Associative learning is driven by prediction error shared among the cues present (blocking).
2. Practice speeds performance with diminishing returns; automaticity can be modelled as moving from computing an answer to retrieving a stored instance.
3. Automaticity needs consistent mapping, and then resists control.
4. Transfer depends on shared elements or structure; far transfer is rare.
5. What slows acquisition can improve retention (desirable difficulties).
6. Experience across a family of tasks teaches the family's structure (learning sets, meta-learning).
