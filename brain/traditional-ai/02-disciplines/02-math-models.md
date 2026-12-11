# Mathematical models of the brain → traditional AI

Source: `../../03-math-models/` (16 files) and `../../02-model-families/`.

Most brain models have a direct descendant, or a twin, in mainstream ML. This file pairs them.

| brain/ model file | Brain model | ML twin | Notes |
|---|---|---|---|
| 01 neuron models | Hodgkin–Huxley, LIF, rate units | ReLU/GELU rate units; surrogate-gradient SNNs | ML dropped membrane dynamics; SNNs bring them back for efficiency |
| 02 dendrites | cable theory, active dendrites | active-dendrite nets for continual learning (Iyer et al. 2022); gated linear networks | dendritic gating ≈ context-dependent subnetwork selection |
| 03 synapse models | short-term facilitation/depression | fast weights; linear-attention state | Ba et al. 2016; Schlag et al. 2021 [K] |
| 04 plasticity rules | Hebb, BCM, STDP, three-factor, homeostatic | linear attention (Hebbian outer product); **DeltaNet (delta rule)**; e-prop (three-factor); Backpropamine (neuromodulated) | the delta rule is shared verbatim |
| 05 network models | E/I balanced nets, reservoir | echo state networks; RNNs; Dale's-law ANNs | reservoir computing = fixed recurrent + trained readout |
| 06 neural mass | Wilson–Cowan, Jansen–Rit | mean-field theory of deep nets (Schoenholz et al. 2017) | used to set initialisation |
| 07 oscillators | Kuramoto, coupled oscillators | coRNN, LinOSS, AKOrN (Kuramoto neurons, Miyato et al. 2025); RoPE (fixed rotations); complex diagonal SSMs | oscillation as a carrier for binding and long memory |
| 08 neural fields | Amari fields, bumps | continuous attractors in trained RNNs; neural operators | DFT peaks ≈ self-sustained activity in RNNs |
| 09 attractor networks | Hopfield, ring/line attractors | **attention = modern Hopfield** (Ramsauer et al. 2021); energy-based models; RNNs trained on path integration form ring/grid attractors (Cueva & Wei 2018; Banino et al. 2018) | the cleanup step of VSA-slot is one attention read |
| 10 whole-brain models | connectome-constrained dynamics | connectome-constrained RNNs (e.g. fly visual system models) | niche in ML |
| 11 reinforcement learning | TD, actor–critic, distributional | identical (Sutton & Barto; Dabney et al. 2020) | the one area where brain and ML share a field |
| 12 Bayesian / predictive / decision | predictive coding, free energy, DDM | VAEs (ELBO = negative free energy), diffusion models, PredNet; ACT/PonderNet halting | ELBO is variational free energy [LIT] |
| 13 neural coding | efficient coding, sparse coding, normalization | sparse autoencoders; divisive normalisation layers (GDN); LayerNorm; information bottleneck | SAEs recover superposed features |
| 14 criticality | edge of chaos, avalanches | edge-of-chaos initialisation; dynamical isometry (Pennington et al. 2017) | trainability peaks near criticality |
| 15 measuring activity | EEG/fMRI/decoding, RSA | probing, RSA between model and brain, "brain score" | RSA is shared method |
| 16 brain-inspired ML | (already an ML list) | — | see that file; this directory extends it |

## What the math says about building it conventionally

1. **Holding is an attractor problem, and attention gives you attractors for free.** A softmax read over a codebook converges to the nearest stored pattern in one step when β (inverse temperature) is high. So the VSA cleanup in `09-cognitive-science.md` is just an attention layer whose keys are the codebook.
2. **The delta rule is the bridge.** RDM-01's S, DeltaNet, Titans (a deep, momentum version) and the Widrow–Hoff rule are one family. Any traditional rebuild of Nagare's storage would start from Gated DeltaNet, which is why it is already a Sprint 3 baseline.
3. **Oscillators are back in ML** as stable long-memory carriers (LinOSS) and binding mechanisms (AKOrN). That keeps the "oscillatory S" conditional arm in Nagare connected to live ML work.
4. **Free energy = ELBO.** Predictive-processing claims translate into standard variational objectives; nothing exotic is needed to train them.

## Where ML's math is thinner than brain/'s

- **Barrier dynamics** (Kramers escape time) are not used to reason about gate saturation or memory lifetime in trained nets. They could be: the expected hold time of a sigmoid gate under activation noise is a Kramers-type calculation [CONJ].
- **Homeostatic plasticity** has almost no counterpart in deployed models.
- **Neural fields and metric continuous slots** appear in robotics RNNs but not in LLMs, which handle metric quantities (positions, angles, times) through tokens.
