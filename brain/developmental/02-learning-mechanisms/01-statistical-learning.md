# Learning mechanisms: statistical learning, rules, curiosity

## 1. Statistical learning [K]

**Saffran, Aslin & Newport (1996).**
- 8-month-olds hear 2 minutes of a continuous syllable stream made of 4 trisyllabic "words," with transitional probability (TP) 1.0 within words and 0.33 between them.
- At test they discriminate words from part-words (Aslin, Saffran & Newport 1998 controlled for frequency).
- **The computation:** TP(y|x) = f(xy)/f(x). Word boundaries sit at TP dips.

**Scope** [K]:
- visual sequences (Kirkham, Slemmer & Johnson 2002);
- tones;
- non-adjacent dependencies, learned later and with constraints (Gómez 2002: variability helps);
- cross-situational word learning (Smith & Yu 2008);
- rhesus monkeys and tamarins also segment (Hauser et al. 2001).

**Rules vs statistics** [K, DEBATED]:
- Marcus et al. 1999: 7-month-olds generalize ABA vs ABB patterns to new syllables.
- Simple recurrent networks fail this without extra machinery. The debate is about variable binding versus similarity-based generalization.

## 2. Constraints and biases on word learning [K]

| Bias | Finding | Source |
|---|---|---|
| Fast mapping | one exposure → a lasting partial mapping | Carey & Bartlett 1978 |
| Mutual exclusivity | a new word goes to the object without a name | Markman & Wachtel 1988 |
| Shape bias | count nouns extend by shape at about 24 months; *training* it accelerates vocabulary | Landau, Smith & Jones 1988; Smith et al. 2002 |
| Whole-object assumption | a word labels the whole object, not a part | Markman 1990 |
| Social cues | gaze-following decides the referent | Baldwin 1991 |

Smith's shape-bias training is a **learned inductive bias**: a learned prior speeds later learning. A developmental instance of meta-learning.

## 3. Curiosity and active learning [K]

- **Goldilocks** (Kidd et al. 2012; `../01` §4): attention follows intermediate predictability.
- **Learning progress** (Oudeyer, Kaplan & Hafner 2007; Gottlieb et al. 2013): agents choose activities where prediction error is *decreasing*. This produces a self-organized curriculum with developmental stages.
- **Infants learn more from surprise:** after a VOE event, infants explore the violating object and learn about it better (Stahl & Feigenson 2015).

## 4. Starting small and critical periods [K]

**"Less is more"** (Newport 1990): children's limited memory may help them extract morphology.

**Elman (1993):** an SRN learned grammar only when given incremental input or a growing memory window. **Rohde & Plaut (1999)** failed to replicate the advantage under other parameters: starting small is not necessary in general [DEBATED].

**Curriculum learning** (Bengio et al. 2009): easy-to-hard ordering speeds convergence. Results are task-dependent.

**Critical periods:**
- Hubel & Wiesel, monocular deprivation.
- Second-language phonology: perceptual narrowing of non-native contrasts by 10–12 months (Werker & Tees 1984).
- Plasticity closes through stabilizing mechanisms, such as perineuronal nets and the E/I balance (Hensch 2005).

## Summary of principles

1. Infants extract sequential structure from transitional statistics with very little exposure.
2. Abstract-pattern generalization (ABA) is the contested boundary: similarity vs variables.
3. Learned biases speed later learning (shape bias = a learned prior).
4. Exploration targets intermediate predictability and learning progress, which produces a self-organized curriculum.
5. Easy-to-hard ordering and limited early capacity can help, but not universally.
6. Plasticity windows close through active stabilization.
