# Neural coding

How information is represented in spikes and population activity.

## Codes

| Code | Information carried by | Evidence |
|---|---|---|
| **rate** | spike count in a window | most sensory tuning curves (Adrian 1926) |
| **temporal** | precise spike times, latency | first-spike latency in touch and vision (Johansson & Birznieks 2004); auditory timing to µs |
| **phase** | spike time relative to an oscillation | theta phase precession (O'Keefe & Recce 1993) |
| **population** | joint activity of many neurons | M1 population vector; distributed category codes |
| **sparse** | few active neurons per stimulus | hippocampal DG, olfactory Kenyon cells, concept cells |
| **synchrony** | coincident spikes binding features | contested (Shadlen & Movshon 1999) |

## Tuning curves and Fisher information

Neuron $i$ with tuning $f_i(s)$ and Poisson noise. Fisher information about $s$:
$$I_F(s)=\sum_i\frac{f_i'(s)^2}{f_i(s)}\quad\text{(independent Poisson)},\qquad \operatorname{Var}(\hat s)\ge\frac1{I_F(s)}\ \text{(Cramér–Rao)}.$$
Information is highest on the flanks of tuning curves, not at their peaks. With correlated noise, $I_F=f'^\top\Sigma^{-1}f'$; only "differential correlations" proportional to $f'f'^\top$ limit information in large populations (Moreno-Bote et al. 2014).

## Information theory

Mutual information between stimulus $S$ and response $R$:
$$I(S;R)=H(R)-H(R\mid S)=\sum_{s,r}p(s,r)\log_2\frac{p(s,r)}{p(s)p(r)}.$$
Spike trains carry roughly 1–3 bits per spike in sensory neurons (Rieke et al. 1997, *Spikes*). Estimation needs bias corrections (Panzeri & Treves 1996; shuffling, extrapolation). Channel capacity bounds what any code can transmit.

## Efficient coding

**Redundancy reduction** (Barlow 1961; Attneave 1954): early sensory codes should remove statistical redundancy.
- **Histogram equalization:** a single neuron's contrast response matches the cumulative distribution of natural contrasts (Laughlin 1981, fly LMC).
- **Whitening:** retinal center-surround filters flatten the 1/f² power spectrum of natural images at high SNR and smooth at low SNR (Atick & Redlich 1990).
- **Sparse coding** (Olshausen & Field 1996): $\min_{\Phi,a}\lVert x-\Phi a\rVert^2+\lambda\sum_i\lvert a_i\rvert$ learns Gabor-like V1 receptive fields from natural images. ICA gives similar results (Bell & Sejnowski 1997).
- **Efficient coding with costs:** maximize $I(S;R)-\lambda\cdot\text{cost}$; predicts low firing rates and sparse codes.
- **Adaptation:** codes re-tune to changing statistics within seconds (Fairhall et al. 2001), preserving information.

## Population geometry

- **Neural manifolds:** population activity lies near a low-dimensional subspace or manifold. Dimensionality via participation ratio $\text{PR}=\frac{(\sum\lambda_i)^2}{\sum\lambda_i^2}$ of the covariance eigenvalues.
- **High-dimensional, power-law codes:** V1 responses to natural images have covariance spectra decaying as $1/n^\alpha$ with α ≈ 1, the smoothest possible while staying high-dimensional (Stringer et al. 2019).
- **Mixed selectivity** gives high dimensionality and linear separability (Rigotti et al. 2013).
- **Abstraction / disentanglement:** factorized geometries generalize across conditions (Bernardi et al. 2020, cross-condition generalization).
- **Representational similarity analysis** (Kriegeskorte, Mur & Bandettini 2008): compare dissimilarity matrices across brain regions, models and species.
- **Representational drift:** single-neuron tuning changes over days while population-level behavior is stable (Driscoll et al. 2017).

## Decoding

Population vector, optimal linear estimator, maximum likelihood, Bayesian decoding (place-cell position decoding: $p(x\mid n)\propto p(x)\prod_if_i(x)^{n_i}e^{-\tau f_i(x)}$; Zhang et al. 1998), and machine-learning decoders used in brain–computer interfaces. Decodability does not show that the brain uses the information (probing vs causal intervention).

## Encoding models

Predict responses from stimulus features: GLMs, receptive-field models, and deep-network features regressed onto voxels or neurons (Naselaris et al. 2011; Yamins et al. 2014). Benchmarks: Brain-Score.
