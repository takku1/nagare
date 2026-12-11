# Foundations: classical descriptions and computational frameworks

## 1. Classical descriptions [V]

**Kraepelin, mania (1921).** "Extraordinary Distractibility of Attention … The patients gradually lose the capacity for the choice and arrangement of impressions; each striking sense-stimulus obtrudes itself on them with a certain force, so that they usually attend to it at once … it digresses again with uncommon ease to any fresh stimulus" (`raw/kraepelin-1921-...`:1126–1134). Selection lost, salience capture: an **over-open entry gate**. Flight of ideas is listed under disorders of association (:177).

**Kraepelin, depression (1921).** "Generally nothing at all occurs to the patients at first, and the train of thought must be laboriously spun out by a special effort of volition. Thus arises a great dulness and retardation of thought … 'I cannot think any longer'" (:1636–1642). Slowed, effortful entry and **under-supply** to the present.

**Kraepelin, dementia praecox (1919).** "a peculiar destruction of the internal connections of the psychic personality … predominat[ing] in the emotional and volitional spheres" (`raw/kraepelin-1919-...`:700–704). Weakening of volitional impulse (:207).

**Bleuler (1911).** He coined "schizophrenia." The core is **Spaltung**, a splitting of psychic functions: "die Persönlichkeit [verliert] ihre Einheit … die psychischen Komplexe fließen nicht mehr wie beim Gesunden zu einem Konglomerat von Strebungen mit einheitlicher Resultante zusammen" (the personality loses its unity; the psychic complexes no longer merge, as in the healthy, into a conglomerate of strivings with a unified resultant; `raw/bleuler-1911-...`:1176–1182). This is a failure of **integration** (one resultant from many complexes). Loosened association is primary (:480, :765).

**Burton (1621).** Idleness is the great cause and solitude the risk: "Be not solitary, be not idle" (`raw/burton-1621-...`:44527–44528; idleness as cause :1191). An early behavioural-activation prescription. Rumination thrives without engagement.

## 2. Computational psychiatry frameworks [K]

**Definitions** (Montague et al. 2012; Huys, Maia & Frank 2016):
- **data-driven:** machine-learning classification and prediction;
- **theory-driven:** mechanistic models (RL, Bayesian, biophysical) whose parameters index dysfunction.

**Tools:**
- **Model-based parameter fitting:** fit RL or Bayesian models to choices and compare parameters across groups. Hierarchical Bayes; model comparison by protected exceedance probability.
- **HGF** (Mathys et al. 2011; 2014): a hierarchical Gaussian filter with precision-weighted prediction errors across levels, where each level's volatility is tracked by the level above. Belief update at level i:

$$\Delta\mu_i = \frac{\hat\pi_{i-1}}{\pi_i}\,\delta_{i-1}$$

  that is, the update is weighted by the ratio of the lower level's predicted precision to the current level's precision.
- **Attractor models:** Hopfield or biophysical networks where disorders are changes in the attractor landscape (depth, width, number of basins). Rolls, Loh & Deco 2008: schizophrenia as shallow, unstable attractors from NMDA hypofunction.
- **Active inference / predictive coding** (Friston): symptoms as aberrant precision on priors vs likelihoods.

**RDoC** (Insel et al. 2010): dimensional constructs (positive and negative valence, cognitive systems, arousal) instead of DSM categories.
