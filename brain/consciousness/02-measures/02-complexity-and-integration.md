# Complexity and Integration Measures

Quantities used to estimate "how conscious" a system or brain state is. None equals IIT's Φ; each captures some mix of **differentiation** (many distinct states) and **integration** (those states depend on the whole).

## 1. The common intuition

| Regime | Differentiation | Integration | Example | Consciousness |
|---|---|---|---|---|
| Independent units | high | ~0 | white noise, disconnected parts | low |
| Fully synchronized | ~0 | high | seizure, NREM slow waves | low |
| Integrated + differentiated | high | high | waking cortex | high |

A good measure peaks in the third regime and is low in both others.

## 2. Neural complexity (Tononi, Sporns & Edelman 1994)

For a system $X$ of $n$ units, $X_j^k$ the $j$-th subset of size $k$:

$$C_N(X) = \sum_{k=1}^{\lfloor n/2 \rfloor} \Big\langle \mathrm{MI}\big(X_j^k;\, X \setminus X_j^k\big) \Big\rangle_j$$

Equivalently:

$$C_N(X) = \sum_{k=1}^{n}\left[\frac{k}{n}\, I(X) - \big\langle I(X_j^k)\big\rangle_j\right]$$

where $I(\cdot)$ is multi-information. $C_N$ is high when small subsets are relatively independent but large subsets are highly integrated. Zero for fully independent and for fully redundant systems.

## 3. Practical integrated-information proxies

All operate on time series $X_t$ with lag $\tau$, partition $P = \{M^1, \dots, M^r\}$.

### Whole-minus-sum (Barrett & Seth 2011; "Φ_AR" for autoregressive Gaussian data)

$$\Phi_{\text{WMS}}(\tau) = I(X_{t-\tau}; X_t) - \sum_{k} I(M^k_{t-\tau}; M^k_t)$$

evaluated at the **minimum information bipartition** with normalization $K = (r-1)\min_k H(M^k)$. Can be negative when parts carry redundant information.

### Φ* — mismatched decoding (Oizumi et al. 2016)

$$\Phi^* = I(X_{t-\tau}; X_t) - I^*(X_{t-\tau}; X_t)$$

$I^*$ is the information a decoder extracts if it assumes the partitioned (disconnected) model. Satisfies $0 \le \Phi^* \le I$.

### Φ_G — geometric integrated information (Oizumi, Tsuchiya & Amari 2016)

$$\Phi_G = \min_{q \in \mathcal{M}_{\text{cut}}} D_{\mathrm{KL}}\big[p(X_{t-\tau}, X_t)\,\|\,q(X_{t-\tau}, X_t)\big]$$

$\mathcal{M}_{\text{cut}}$: distributions in which causal links across the partition (from past of one part to present of another) are removed. This is an m-projection; Pythagorean decomposition guarantees $0 \le \Phi_G \le I$ and monotonicity under adding links.

### Comparison (Mediano, Seth & Barrett 2019)

Proxies disagree in sign, magnitude and behavior across simple systems. No consensus best measure. Choose by property needed (non-negativity, upper bound by MI, Gaussian closed form).

## 4. Synergy-based measures

- **O-information**: $\Omega = I(X) - B(X)$. Synergy-dominated brain subsystems are found in transmodal association cortex (Luppi et al. 2022).
- **ΦID** (Mediano et al. 2021): decomposes $I(X_t; X_{t+1})$ into persistent synergy, redundancy, transfer and so on. Its revised Φ, $\Phi_R$, removes the double-counted redundancy that makes WMS negative.
- **Causal emergence via ΦID** (Rosas et al. 2020): a macroscopic feature $V_t$ shows emergence if $I(V_t; V_{t+1})$ exceeds what its parts predict individually.

## 5. Signal complexity (spontaneous data)

### Lempel-Ziv complexity (LZc)

1. Binarize each channel (e.g., threshold at mean of Hilbert amplitude).
2. Concatenate (channels × time) or per channel.
3. Count distinct phrases $c(n)$ in the LZ76 parsing.
4. Normalize: $\mathrm{LZc} = c(n)\,\log_2 n / n$, or divide by the value for a shuffled surrogate.

Results (Schartner et al. 2015, 2017): LZc falls under propofol, NREM; rises under ketamine, LSD, psilocybin relative to wake. `[supported]`

### Entropy measures

- **Permutation entropy** (Bandt & Pompe 2002): entropy of ordinal patterns of length $m$.
- **Sample / multiscale entropy** (Costa et al. 2002): regularity across coarse-grained timescales.
- **Weighted symbolic mutual information (wSMI)** (King et al. 2013): information sharing between EEG sites using ordinal symbols; separates MCS from UWS.

### Spectral exponent

Aperiodic power spectrum $P(f) \propto f^{-\beta}$. Steeper slope (larger $\beta$) in NREM and anesthesia; proposed index of excitation/inhibition balance (Gao et al. 2017; Lendner et al. 2020; Colombo et al. 2019). `[supported]`

## 6. Perturbational Complexity Index (PCI)

Casali et al. (2013). "Zap and zip."

1. **Zap**: TMS pulse to cortex; record high-density EEG.
2. Source-reconstruct; bootstrap statistics give a binary matrix $SS(x, t)$ of significant activations (sources × time).
3. **Zip**: compute LZ complexity of $SS$, normalized by its source entropy:

$$\mathrm{PCI} = \frac{c_L(SS)\,\log_2 L}{L\,H(SS)}, \qquad L = N_{\text{sources}} \times N_{\text{samples}}$$

Measures how **integrated** (response spreads) and **differentiated** (spread is not stereotyped) the brain's causal response is.

| Condition | PCI range (Casali 2013; Casarotto 2016) |
|---|---|
| Wake | ~0.44–0.67 |
| REM, ketamine anesthesia (dreams reported) | wake-like |
| NREM, propofol, xenon, midazolam | ~0.12–0.31 |

- Empirical cut-off **PCI\* = 0.31** separates conscious from unconscious conditions in a benchmark population with no errors (Casarotto et al. 2016).
- Applied to patients: high sensitivity in MCS (~95%); a minority of UWS patients show high PCI, suggesting covert consciousness.
- **PCI_ST** (Comolatti et al. 2019): state-transition variant, sensor space, PCA, faster.

PCI is interventional: closer in spirit to IIT's cause-effect approach than spontaneous measures. It remains a proxy, not Φ.

## 7. Causal density (Seth 2005)

$$\mathrm{cd}(X) = \frac{1}{n(n-1)} \sum_{i \neq j} \mathcal{F}_{X_j \to X_i \mid X_{\text{rest}}}$$

Mean conditional Granger causality. High when units are both causally independent (differentiated) and causally interacting (integrated).

## 8. Effective information and causal emergence (Hoel)

$$\mathrm{EI}(T) = \frac{1}{N}\sum_i D_{\mathrm{KL}}\big(W_i^{\text{out}}\,\|\,\langle W^{\text{out}} \rangle\big)$$

Macro-scale TPMs can have higher EI than micro (causal emergence) by reducing degeneracy or increasing determinism. Parallel to IIT's exclusion postulate over spatiotemporal grain.

## 9. Summary table

| Measure | Input | Interventional | Captures | Strongest use |
|---|---|---|---|---|
| $C_N$ | covariance / joint dist. | no | integration + segregation balance | theory, models |
| Φ_WMS / Φ* / Φ_G | time series | no | dynamical integration across partition | models, small recordings |
| PyPhi Φ (IIT) | causal TPM | yes | IIT's intrinsic integration | toy systems ≤ ~12 units |
| O-info, ΦID | time series | no | synergy vs redundancy | network neuroscience |
| LZc, PE, MSE | EEG/MEG | no | signal diversity | anesthesia, psychedelics |
| wSMI | EEG | no | information sharing | DoC diagnosis |
| Spectral exponent | EEG | no | E/I balance | anesthesia, sleep |
| PCI | TMS-EEG | yes | integrated + differentiated causal response | DoC, gold-standard state marker |
| Causal density | time series | no (predictive) | causal integration | models |
| EI | TPM | yes | causal power at a scale | emergence |
