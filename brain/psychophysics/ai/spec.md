# Proposed spec: the psychophysics readout layer (PSY-R)

**What it is.** An analysis library applied to any Nagare checkpoint. It is not a model component. It turns task outputs into psychophysical quantities, so that every later claim is reported in a common currency.

## Interface

`psyr.analyze(logits, labels, strength=None, conf=None, steps=None) -> dict`

| Output | Computation | Needs |
|---|---|---|
| `dprime`, `criterion` | z(H) − z(F); −(zH + zF)/2, with log-linear correction | binary labels |
| `zroc_slope` | from graded logit thresholds | binary labels |
| `psychometric` | ML fit of γ + (1−γ−λ)Φ((x−α)/β) | `strength` |
| `meta_dprime`, `m_ratio` | Maniscalco & Lau MLE (type-2 ROC fit) | `conf` (default: max softmax) |
| `calibration` | ECE; reliability curve; Peirce slope: fit c in conf = c·logit(p) | `conf` |
| `settle_time` | first think step after which the argmax never changes | per-step logits `steps` |
| `ddm_fit` | fit (v, a, T_er) to (accuracy, settle-time distribution) per strength (EZ-diffusion: Wagenmakers et al. 2007) | `steps`, `strength` |
| `kernel` | reverse correlation of evidence fluctuations with choice | per-token evidence |

## Smoke tests (in order, each standalone)

1. **S1 Synthetic SDT recovery.**
   - Generate Gaussian evidence with known d′ ∈ {0.5, 1, 2} and c ∈ {−0.5, 0, 0.5}.
   - **Pass:** recovered values within ±0.05 at n = 10,000.
2. **S2 Synthetic meta-d′.**
   - Generate a confidence readout from the same evidence (ideal) and from evidence plus noise.
   - **Pass:** M-ratio ≈ 1 (±0.1) for ideal; < 1 for the noisy one.
3. **S3 EZ-diffusion recovery.**
   - Simulate a DDM with known (v, a, T_er).
   - **Pass:** recovered within 10%.
4. **S4 On a real checkpoint.**
   - Run PSY-R on the RDM-01 binding task.
   - **Pass:** finite d′ and calibration values are reported. There is no pass threshold on the values themselves: this is a smoke test of the plumbing.

**Location when built:** `nagare/analysis/psyr.py` (owned by the Nagare agent). This document is the spec.
