# Primer 1: neural networks and how they are trained

What "traditional AI" means in this directory: models made of differentiable layers, trained end to end by gradient descent on a loss. This file covers the base layer everything else sits on.

## The unit and the layer

An artificial neuron computes `y = φ(w·x + b)`: a weighted sum and a fixed nonlinearity φ (ReLU, GELU, SiLU). A layer does many at once, `y = φ(Wx + b)`. Stacking layers gives a multilayer perceptron (MLP). [LIT]

Compared with `../../03-math-models/01-neuron-models.md`, this is a rate neuron with no membrane dynamics, no spikes, no dendrites and no time. All of the brain's temporal behaviour must come from the *architecture* (recurrence, attention), not from the unit.

## Learning: one loss, one global signal

- **Loss** L(θ): a scalar measuring error, such as cross-entropy for classification or next-token prediction.
- **Backpropagation** computes ∂L/∂θ for every parameter by the chain rule.
- **Optimizer**: SGD or Adam/AdamW moves θ against the gradient. Learning rate, momentum and weight decay are its knobs.
- **Self-supervised pretraining**: the label is part of the data. For a language model the target is the next token, so any text is training data.

The brain contrast (`../../01-neuroscience/17-learning-and-plasticity.md`): synapses learn from local signals plus a few broadcast modulators (three-factor rules). Backprop sends a precise per-synapse error. Mainstream ML accepts that biological implausibility in exchange for scale.

## Normalization, residuals, regularization

- **Residual connections** `x ← x + f(x)`: each layer adds to a running vector, the *residual stream*. It is the model's working state within one position (see primer 3).
- **LayerNorm / RMSNorm**: rescale activations. This is a divisive normalization (`../../03-math-models/13-neural-coding.md`).
- **Dropout, weight decay**: regularizers. Dropout is a random lesion during training, which makes networks robust to the lesions in `../04-evaluation/02-lesions-and-readouts.md`.

## Representations

- **Embeddings**: each token maps to a learned vector.
- **Distributed codes**: concepts are directions, not single units.
- **Superposition** (Elhage et al. 2022) [K]: a d-dimensional layer can represent many more than d sparse features, at the cost of interference. This is the ML version of the VSA capacity law in `../../UNDERLYING-ANALYSIS.md` §3.2.

## Scale

Performance improves smoothly as a power law in parameters, data and compute (Kaplan et al. 2020; Hoffmann et al. 2022) [K]. This is why mainstream ML prefers general architectures plus scale to hand-built mechanisms, the "bitter lesson" (Sutton 2019) [K].

**Why it matters here.** Every proposal in `brain/` competes with this default. A mechanism earns its place only if it beats the same parameter budget spent on a plain transformer, or buys something scale does not (bounded memory, a causal test, a controllable failure mode).

## Read next

`02-recurrence-gating-ssm.md`: how networks carry the past.
