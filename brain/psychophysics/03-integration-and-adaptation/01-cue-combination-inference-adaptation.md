# Cue combination, perception as inference, adaptation

## 1. Unconscious inference [V]

**Helmholtz (1867; Eng. 1925).** Perception results from "unconscious conclusions" that are "equivalent in their consequences to the so-called conclusions from analogy" (`raw/helmholtz-1925-...v3`:847–851). They are "irresistible" (:866): knowing better does not dispel them. The ancestor of Bayesian perception and predictive processing.

## 2. Maximum-likelihood cue combination [K]

**Setup.** There are two independent Gaussian cues to a quantity s: estimates ŝ₁ and ŝ₂ with variances σ₁² and σ₂².

**The maximum-likelihood estimate** (the minimum-variance unbiased linear estimate):

$$\hat s = w_1 \hat s_1 + w_2 \hat s_2, \quad w_i = \frac{1/\sigma_i^2}{1/\sigma_1^2 + 1/\sigma_2^2}$$

$$\sigma^2_{\text{comb}} = \frac{\sigma_1^2 \sigma_2^2}{\sigma_1^2 + \sigma_2^2} \le \min(\sigma_1^2, \sigma_2^2)$$

**Derivation.** The product of the two Gaussian likelihoods is Gaussian, with precision equal to the sum of the precisions. Equivalently, minimize Var(w ŝ₁ + (1 − w) ŝ₂) over w.

**Evidence:**
- visual–haptic size (Ernst & Banks 2002): weights follow reliability as visual noise is added;
- audio–visual location (Alais & Burr 2004): ventriloquism reverses when vision is blurred.

**Departures:**
- **Causal inference** (Körding et al. 2007): cues are combined only if they are inferred to share a cause. The model mixes "fused" and "segregated" estimates by the posterior probability of a common cause. Large conflicts break fusion.
- Children under about 8–10 years do not integrate optimally; they use one cue (Gori et al. 2008; Nardini et al. 2008).

## 3. Bayesian observer [K]

posterior ∝ likelihood × prior.

**Priors:**
- slow speed (Weiss, Simoncelli & Adelson 2002): low-contrast motion looks slower;
- light from above;
- cardinal orientations.

**Priors are learnable:** in sensorimotor learning the prior is learned and combined (Körding & Wolpert 2004).

**Efficient coding.** Prior-dependent resolution produces *repulsive* biases away from the prior peak alongside attraction toward it (Wei & Stocker 2015). The framework links discrimination thresholds to perceptual biases: the bias is proportional to the derivative of the squared threshold.

## 4. Adaptation [K]

**Aftereffects:**
- motion aftereffect;
- tilt aftereffect;
- face identity and expression aftereffects (Leopold et al. 2001);
- numerosity adaptation (Burr & Ross 2008).

**Functions:**
- **Gain control / normalization** (Heeger 1992; Carandini & Heeger 2012): the response is r = x^n / (σ^n + Σ x_j^n). This is the "canonical computation."
- **Efficient coding:** adaptation re-centres the dynamic range on the current statistics (Fairhall et al. 2001: rescaling to variance within about 100 ms). Discrimination improves near the adapted value, at the cost of bias elsewhere.

**Weber from adaptation:** divisive normalization by the mean gives ΔI/I = constant.

## Summary of principles

1. Perception is inference: likelihoods combined with priors, automatically and irresistibly.
2. Independent cues combine by inverse-variance weights, and the combined variance is below either alone.
3. Combination depends on inferring a common cause, so large conflicts segregate.
4. Optimal integration is learned during development (about 8–10 years).
5. Adaptation is normalization that re-centres coding on current statistics, which yields Weber-like behaviour and aftereffects.
