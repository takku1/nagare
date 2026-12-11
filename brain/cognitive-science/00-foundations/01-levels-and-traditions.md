# Foundations: levels of explanation and the two traditions

## 1. Two roots [V]

**Boole (1854).** The aim is "to investigate the fundamental laws of those operations of the mind by which reasoning is performed; to give expression to them in the symbolical language of a Calculus" (`raw/boole-1854-...`:394–397). Thought is treated as rule-governed operations on symbols. This is the ancestor of the physical symbol system hypothesis (Newell & Simon 1976) and of the language of thought (Fodor 1975).

**Hume (1739).** Ideas are joined by association, "a gentle force, which commonly prevails." Its three qualities are "RESEMBLANCE, CONTIGUITY in time or place, and CAUSE and EFFECT" (`raw/hume-1739-...`:722–732). The self is "nothing but a bundle or collection of different perceptions, which succeed each other with an inconceivable rapidity, and are in a perpetual flux" (:9000–9003). This is the ancestor of associationism, connectionism and statistical learning, and also of the "bundle" view of the present.

## 2. Marr's three levels (1982) [K]

| Level | Question | Example (stereo vision) |
|---|---|---|
| Computational | what is computed, and why (the goal and constraints) | match features across the eyes under uniqueness and continuity |
| Algorithmic / representational | what representation and procedure | cooperative relaxation (Marr & Poggio 1976) |
| Implementational | the physical realization | disparity-tuned neurons |

**Critiques and extensions:**
- Poggio 2012 adds a level for learning.
- Levels are not independent: constraints flow up from implementation.
- **Rational analysis** (Anderson 1990) works at the computational level with resource limits. **Resource-rational analysis** (Lieder & Griffiths 2020) bridges the computational and algorithmic levels.

## 3. Symbolic vs connectionist [K]

**Fodor & Pylyshyn (1988).** Cognition is **systematic** (if you can think *John loves Mary*, you can think *Mary loves John*) and **productive**. That requires *compositional* representations with constituent structure. Connectionist networks either (a) lack systematicity or (b) merely implement a classical architecture.

**Replies:**
- **Smolensky (1990)**, tensor product representations: structure is distributed, with role ⊗ filler.
- **Chalmers 1990;** functional compositionality without concatenation.
- **van Gelder 1990:** functional vs concatenative compositionality.

**Empirical state** [K]:
- Standard neural networks fail systematic generalization tests: SCAN (Lake & Baroni 2018), COGS (Kim & Linzen 2020).
- Meta-learning for compositionality (MLC; Lake & Baroni 2023) reaches human-like systematic generalization *when trained for it*.
- Large language models show partial systematicity with characteristic failures (Dziri et al. 2023, "Faith and Fate": multi-step composition degrades with depth).

## 4. Physical symbol systems and their limits [K]

- **Newell & Simon (1976):** a physical symbol system is necessary and sufficient for general intelligent action.
- **The symbol grounding problem** (Harnad 1990): symbols need a non-symbolic link to the world.
- **Embodied and situated critiques:** Brooks 1991, "intelligence without representation"; Clark 1997.
