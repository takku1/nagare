# Signal detection theory, confidence and metacognition

## 1. Equal-variance Gaussian SDT [K]

**Setup.** On noise trials the evidence is x ~ N(0,1); on signal trials x ~ N(d′,1). The observer says "yes" when x > c.

- hit rate H = Φ(d′/2 − c′), with the criterion measured from the midpoint;
- false-alarm rate F = Φ(−d′/2 − c′);
- d′ = z(H) − z(F);
- criterion c = −[z(H) + z(F)]/2.

**The optimal criterion** is a likelihood-ratio rule: say "yes" if

$$\ell(x) = \frac{p(x \mid S)}{p(x \mid N)} > \beta^* = \frac{P(N)}{P(S)} \cdot \frac{V_{CR} + C_{FA}}{V_H + C_M}$$

For equal-variance Gaussians, ln ℓ(x) = d′x − d′²/2, so the rule is linear in x (Neyman–Pearson; Green & Swets 1966).

**ROC curves:**
- The ROC traces (F, H) as c varies.
- On z–z axes it is a straight line with slope σ_N/σ_S. Unequal variance gives slope < 1, which is typical in recognition memory (about 0.8; Ratcliff et al. 1992).
- The area under the ROC equals the 2AFC proportion correct: P_c(2AFC) = Φ(d′/√2).

## 2. Confidence: Peirce & Jastrow (1885) [V]

The first randomized, blinded psychophysics experiment. It also contains the first confidence data and evidence of discrimination without awareness.

- **Rating scale:** 0 = "absence of any preference … so that it seemed nonsensical to answer at all," up to 3 = "as strong a confidence as one would have" (`raw/memoirs-nas-v3`:9426–9436).
- **Peirce's results** (1,125 trials, weight differences): errors were 3% at confidence 3, 10% at 2, 18% at 1, and **38% at confidence 0** (:9652–9658). So the observer was 62% correct while reporting no preference at all: discrimination below awareness, and confidence that tracks accuracy.
- **Jastrow's results:** 30% errors at confidence 0 (:9660–9668).
- **Peirce's confidence law:** m = c·log(p/(1−p)), where m is confidence, p the probability of being right, and c an "index of confidence" (:9450–9457). Confidence is the log-odds of being correct, exactly the Bayesian-confidence hypothesis of today (Pouget, Drugowitsch & Kepecs 2016).

## 3. Metacognitive sensitivity [K]

**Type-2 SDT.** How well does confidence discriminate one's own correct from incorrect responses?

- **meta-d′** (Maniscalco & Lau 2012): the type-1 d′ that would produce the observed type-2 ROC if confidence were an ideal readout.
- **M-ratio = meta-d′ / d′:**
  - 1 means ideal metacognition;
  - < 1 means information is lost or noise is added before confidence;
  - > 1 is possible when post-decision evidence is used.
- **Dissociations:**
  - blindsight: d′ > 0 with meta-d′ ≈ 0;
  - prefrontal TMS or lesions reduce the M-ratio with d′ preserved (Rounis et al. 2010; Fleming et al. 2014).
- **Models of confidence:**
  - the Bayesian confidence hypothesis: confidence = P(correct | evidence);
  - the **post-decision evidence accumulation** (2DSD) model (Pleskac & Busemeyer 2010);
  - "positive evidence" heuristics, where confidence tracks evidence *for* the chosen option and ignores evidence against it (Zylberberg et al. 2012; Peters et al. 2017). This is a robust departure from optimality.
- **Data:** the Confidence Database (Rahnev et al. 2020) has more than 145 datasets.

## 4. Thresholds vs continuous evidence [K]

**High-threshold theory** predicts a linear ROC; data show a curvilinear ROC, which favours SDT. Some modern work proposes mixtures or a low threshold (Rouder & Morey 2009) [DEBATED].

**Below-threshold discrimination** (Peirce & Jastrow; blindsight) supports *continuous evidence* plus a separate decision and report stage.

## Summary of principles

1. Sensitivity (d′) and decision bias (c) are separable. The criterion moves with priors and payoffs.
2. The optimal decision is a likelihood-ratio threshold.
3. Confidence is approximately the log-odds of being correct (Peirce 1885 → the Bayesian confidence hypothesis), with known biases toward positive evidence.
4. First-order sensitivity and metacognitive sensitivity dissociate: discrimination without confidence (Peirce's confidence-0 trials; blindsight).
