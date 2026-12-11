# Primer 2: recurrence, gating and state-space models

How a network carries the past when the past is no longer in its input. This is the bounded-present problem (`../../UNDERLYING-ANALYSIS.md` §1) in its native ML form.

## Vanilla RNN

`h_t = φ(W h_{t−1} + U x_t)`. The hidden state h_t is the whole carried past. Trained by backpropagation through time. Fails on long dependencies: gradients vanish or explode as products of Jacobians (Bengio et al. 1994; Hochreiter 1991) [K].

## LSTM and GRU: the gate

The LSTM (Hochreiter & Schmidhuber 1997) [K] adds a cell c_t updated as

```
c_t = f_t ⊙ c_{t−1} + i_t ⊙ c̃_t        f, i = σ(W·[h_{t−1}, x_t])
```

- the **forget gate** f_t near 1 holds;
- the **input gate** i_t near 1 loads.

Both are computed from the current input. This is exactly the gated solution of the hold–update dilemma (`../../UNDERLYING-ANALYSIS.md` §3.1): λ_t = f_t is *input-dependent*. The GRU (Cho et al. 2014) is a lighter variant. xLSTM (Beck et al. 2024) [K] adds exponential gating and a matrix memory.

## Linear RNNs and state-space models (SSMs)

Modern long-sequence models use a *linear* recurrence so it can be trained in parallel:

```
h_t = A h_{t−1} + B x_t        y_t = C h_t
```

- **S4** (Gu et al. 2022) [K]: A, B, C fixed per layer, time-invariant (LTI). Initialised from **HiPPO** (Gu et al. 2020), which projects the input history onto orthogonal polynomials online. The HiPPO-LegS variant uses a scale-invariant measure, which makes it a cousin of the Laplace / time-cell memory in `../../phenomenology/ai/spec.md` (RPB variant B). [CONJ on the closeness of the match]
- **LRU** (Orvieto et al. 2023), **Griffin/Hawk** (De et al. 2024) [K]: diagonal complex or gated linear recurrences.
- **Mamba** (Gu & Dao 2023) [K]: makes Δ, B and C functions of the input (*selective* SSM). The paper's motivating result is that LTI models such as S4 fail **selective copying** and **induction heads**, while the input-dependent version solves them. That is an independent ML demonstration of the §3.1 claim that fixed dynamics cannot both hold and update.
- **Mamba-2** (Dao & Gu 2024) [K] shows these SSMs are a structured form of linear attention (primer 3).

## Linear attention and fast weights: the state as a matrix

Replace h_t with a matrix S_t (a fast-weight memory):

```
linear attention:  S_t = S_{t−1} + v_t k_tᵀ                    read: o_t = S_t q_t
DeltaNet:          S_t = S_{t−1} + β_t (v_t − S_{t−1} k_t) k_tᵀ
Gated DeltaNet:    S_t = α_t S_{t−1} + β_t (v_t − α_t S_{t−1} k_t) k_tᵀ
```

- Schlag, Irie & Schmidhuber (2021) [K]: linear transformers *are* fast-weight programmers.
- DeltaNet (Yang et al. 2024) [K] is the Widrow–Hoff delta rule, which is **the same equation** as the brain/ storage write `S ← S + η m (v − Sk)kᵀ` (`../../UNDERLYING-ANALYSIS.md` §2). The β_t write strength plays the role of the modulator m.
- Gated DeltaNet (Yang, Kautz & Hatamizadeh, ICLR 2025) [V] adds the decay gate α_t. It is the linear-attention layer in Qwen3-Next [V]. Gated DeltaNet-2 (2026) [V] decouples erase and write, which is a step toward separate entry and release operations.
- **Titans** (Behrouz et al., NeurIPS 2025) [V]: a deep MLP memory updated at test time by the gradient of a recall loss, with momentum. The gradient magnitude is called "surprise", and low-surprise tokens are skipped. A Titans-style memory is a *storage* system gated by surprise, which is exactly the role `brain/` assigns surprise (`../../SYNTHESIS.md` P4).
- **TTT layers** (Sun et al. 2024) [K]: the hidden state is itself a small model trained by self-supervised steps.

## The tradeoff ML has measured

Recurrent states have **fixed size**, so they compress. Attention keeps everything but costs memory linear in length. Arora et al. (2023, Zoology / MQAR) [K] showed that recall accuracy on multi-query associative recall tracks recurrent state size, which is the ML form of the capacity law (`../../UNDERLYING-ANALYSIS.md` §3.2). Hybrids (Jamba, Griffin, Qwen3-Next) mix a few attention layers with many recurrent ones.

## What this means for brain/

| brain/ | Here |
|---|---|
| presence H as "the argument of F at every step" | the recurrent state h_t / S_t |
| storage S with delta write | the DeltaNet matrix S_t |
| gate | f_t, Δ_t, α_t |
| leaky slow units fail (RDM-01 slow arm) | LTI SSMs fail selective copying |

The missing piece is that an RNN's state mixes storage and presence in one vector or matrix. Nothing in standard practice tests which content is *present* (drives computation unasked) and which is *stored* (needs a key). See `../01-core/01-bounded-present-in-ml.md`.
