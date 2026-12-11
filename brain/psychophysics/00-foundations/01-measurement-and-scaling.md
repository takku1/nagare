# Foundations: discrimination, scaling, classical methods

## 1. Weber's law [V]

**Weber (1834; 1846).** Discrimination depends on the *ratio* of the stimuli, not their difference:
- lifted weights: about 39:40, so 1/40 (`raw/weber-1846-...`:5778–5780);
- weights by pressure on the skin alone: 1/30, so 29:30 (:5781–5783);
- line lengths: 50:51 to 100:101 for a fine eye, 1/25 for others (:5785–5790).

It is the same whatever units are used: "es kommt nicht auf die Zahl der Grane an … sondern darauf, ob das Übergewicht den 30. oder 50. Teil des Gewichtes ausmacht" (:5803–5807; "what matters is not the number of grains, but whether the excess is the 30th or 50th part of the weight").

**The law:** ΔI / I = k (the Weber fraction).

**Where it fails:**
- near threshold, where ΔI/I rises; a fix is ΔI = k(I + I₀);
- at high intensities for some modalities;
- the "near miss" to Weber's law for pure tones (McGill & Goldberg 1968) [K].

## 2. Fechner's law [V]

**Fechner's integration (1860).** Assume each JND is an equal increment of sensation: dS = c·dI/I (the *Fundamentalformel*). Integrating from the absolute threshold b gives the **Massformel** (measurement formula):

$$S = k \log(I/b)$$

He writes y = k log(β/b) in vol. 2, chapters XVI–XVII (`raw/fechner-1860-...v2`:293–294, formula at :1148). Sensation "nicht als einfache Function des Reizwerthes …, sondern seines Verhältnisses" to threshold (:1149–1150; "not as a simple function of the stimulus value, but of its ratio").

**Critiques:**
- Equal JNDs need not be equal sensation steps (Plateau; Delboeuf).
- **Fullerton & Cattell (1892)** [V]: the error of observation grows "more nearly as the square root of the magnitude" in some conditions (`raw/fullerton-cattell-1892`:1144, :1173), questioning Weber's law. This is Poisson-like noise, an early hint of SDT.

## 3. Stevens' power law [K]

**Direct magnitude estimation** (Stevens 1957; 1975): S = k·I^β. Exponents:

| Continuum | β |
|---|---|
| brightness (5° target) | 0.33 |
| loudness | 0.67 |
| length | 1.0 |
| electric shock | 3.5 |

Cross-modality matching confirms the exponents are consistent: the ratio of the two exponents predicts the slope of the matching function.

**Reconciliation:**
- If the internal noise σ grows in proportion to the internal magnitude μ (scalar variability), Weber's law holds under both log and power transforms. Discrimination data alone cannot pick the transducer.
- **Teghtsoonian (1971):** β ∝ 1/log(dynamic range). Sensory systems map different physical ranges onto a common internal range.

## 4. Classical methods [V for the names]

These are Titchener's (1905) "quantitative" methods (`raw/titchener-1905-...`:712–772).

| Method | Procedure | Estimates |
|---|---|---|
| Method of limits (method of just noticeable differences) | ascending and descending series | threshold; hysteresis (errors of habituation and expectation) |
| Method of average error (reproduction) | the observer adjusts a comparison to match | point of subjective equality (PSE) and its variability |
| Method of constant stimuli (right and wrong cases) | fixed set of stimuli, random order, 2-alternative forced choice (2AFC) | the full psychometric function |
| Adaptive staircases | QUEST (Watson & Pelli 1983); 1-up-2-down (converges to 70.7%; Levitt 1971) | an efficient threshold estimate |

## 5. Thurstone's law of comparative judgment [V]

**Thurstone (1927).** Each stimulus produces a normally distributed *discriminal process*. The proportion judging j > i gives the scale distance:

$$S_1 - S_2 = x_{12}\sqrt{\sigma_1^2 + \sigma_2^2 - 2 r \sigma_1 \sigma_2}$$

(`raw/psychrev-1927-...`:2305), where x₁₂ is the normal deviate of P(1 > 2) (:2311). **Case V** assumes equal variances and no correlation: S₁ − S₂ = x₁₂·σ√2 (:2546–2564).

It applies to "qualitative comparative judgments such as those of excellence" as well as to physical ones (:2148–2150). This makes it the ancestor of SDT, of paired-comparison scaling, and of Bradley–Terry / Elo models (the logistic version).

## 6. Psychometric function [K]

$$\Psi(x) = \gamma + (1 - \gamma - \lambda)\,F(x; \alpha, \beta)$$

- γ is the guess rate (0.5 for 2AFC);
- λ is the lapse rate;
- F is cumulative normal, logistic or Weibull;
- α is the threshold, β the slope.

Fit by maximum likelihood (Wichmann & Hill 2001). An unmodelled lapse rate biases the slope.
