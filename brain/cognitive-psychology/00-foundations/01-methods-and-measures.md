# Methods and measures

How cognitive psychology turns behavior into numbers. Every later file uses these.

## 1. Mental chronometry

**Donders' subtraction method** (1868). There are three reaction types:
- (a) one stimulus, one response;
- (b) several stimuli, each with its own response;
- (c) several stimuli, respond to one only.

Their differences estimate stage durations: $RT_c - RT_a$ is discrimination time and $RT_b - RT_c$ is choice time. The method assumes **pure insertion**: adding a stage leaves the others unchanged. That assumption is often false. [K]

**Sternberg's additive-factors method** (1969). If two experimental factors affect different serial stages, their effects on mean RT add (no interaction). If they interact, they share a stage. This drops pure insertion and keeps serial, discrete stages. [K]

**Memory scanning** (Sternberg 1966). For a memory set of size $s$, $RT = a + b\,s$ with $b \approx 38$ ms per item, and the same slope for "yes" and "no" trials. That pattern implies serial *exhaustive* comparison, though parallel limited-capacity models can mimic it (Townsend 1971, model mimicry). [K]

Early timings in the source texts: Cattell (1886) measured perception times for colours, letters, words and pictures. A word is only slightly slower than a single letter: *"we do not therefore perceive separately the letters of which a word is composed, but the word as a whole"* (`raw/cattell-1886-time-cerebral-operations-pt3-4.txt`:271–273).

## 2. Accuracy and sensitivity

**Signal detection theory** (Green & Swets 1966). Signal and noise produce internal evidence $x \sim \mathcal N(\mu_s, 1)$ or $\mathcal N(\mu_n, 1)$, and the observer responds "yes" if $x > c$.

$$d' = z(H) - z(F), \qquad c = -\tfrac12\,[z(H) + z(F)]$$

Here $H$ is the hit rate, $F$ the false-alarm rate and $z$ the inverse normal CDF. An ROC that is linear in $z$-space with slope $\sigma_n/\sigma_s$ tests the equal-variance assumption. Recognition memory typically gives a slope around 0.8 (an unequal-variance signal distribution). [K]

**Working-memory capacity estimates** from change detection ($N$ = set size):
- Single-probe display (Cowan 2001): $K = N\,(H - F)$.
- Whole-display change (Pashler 1988): $K = N\,(H - F)/(1 - F)$.

Both assume a slot model, where an item is either fully in memory or absent. [K]

**Mixture model for continuous report** (Zhang & Luck 2008). Report a feature (e.g. a colour angle) of a cued item:

$$p(\hat\theta) = (1-g)\,\phi_\kappa(\hat\theta - \theta) + \frac{g}{2\pi}$$

$\phi_\kappa$ is a von Mises density with precision $\kappa$, and $g$ is the guess rate. Bays et al. (2009) added a swap term: reporting a non-target item's feature, i.e. a binding error. [K]

## 3. Speed and accuracy together

Speed and accuracy trade off, so neither alone measures performance. The standard joint models are sequential sampling models (`05-judgment-decision`). They split the data into drift (evidence quality), boundary (caution), non-decision time and start-point bias. [K]

## 4. Learning and forgetting measures

**Savings** (Ebbinghaus 1885). Relearning saves work even when nothing can be recalled:

$$Q = 100 \cdot \frac{L_1 - L_2}{L_1}$$

$L_1$ is the original learning time and $L_2$ the relearning time. Savings detects memory below the recall threshold, a graded measure of trace strength. [V: `raw/ebbinghaus-1913-memory.txt`, the values in `03-long-term-memory`]

## 5. Inference standards

- **Dissociation logic** (single and double) is owned by `../neuropsychology/` once that directory is built; the same logic applies to task manipulations here.
- **Replication:** the Open Science Collaboration (2015) replicated about 36% of 100 psychology effects (by significance), with cognitive effects more robust than social ones. Each file marks shaky effects [DEBATED]. Robust effects in this directory include Stroop, the serial-position curve, spacing, testing, mental rotation, the attentional blink and PRP. Ego depletion is the standard counterexample, and it is not used here. [K]
