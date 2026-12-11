# The Held Present Transformer (HPT)

The single machine of `../../UNDERLYING-ANALYSIS.md` §4, built only from standard ML parts. Reference code: `../code/hpt.py` (runs; smoke tests in `../code/test_hpt.py` pass on CPU, 2026-12-10).

Status: **design v0.1 [SPEC]**. Mechanism checked by unit tests; no performance claims.

## 1. Design goal

A sequence model with:
- **bounded memory**: no KV cache growing with length;
- **separate carriers** for storage and presence, so each can be lesioned on its own;
- **gates that are named decisions**: entry, hold, release, reset;
- a **monitor** whose outputs feed the gates;
- a **standard training story**: backprop on an LM loss, plus auxiliary heads and an optional RL phase.

## 2. State

| Part | brain/ name | Conventional form | Shape |
|---|---|---|---|
| storage | S | Gated DeltaNet fast-weight matrix | B × d × d |
| retention | R | ring buffer of the last w token states (sliding window) | B × w × d |
| slots | H | K memory vectors, latched | B × K × d |
| monitor | o | per-slot occupancy, age, reliability | B × 3K |

Plus, in a full model, the pretrained weights as slow storage.

## 3. One step

All equations as implemented in `HPTBlock.step` (`../code/hpt.py`).

| Operation | Equation | Core | Standard ancestor |
|---|---|---|---|
| retention | R_t = [x_t, R_{t−1}[0 : w−1]]; candidate c_t = R_{t−1}[w−1] | 5 | sliding-window attention |
| storage write | S_t = α_t S_{t−1} + β_t (v_t − α_t S_{t−1} k_t) k_tᵀ, β_t = β₀ σ(a·‖ε_t‖² + b) | 3 (surprise → storage) | Gated DeltaNet; Titans-style surprise gain |
| storage read | s_t = S_t q_t | 2 | linear attention |
| monitor | o_t = [occ_k, tanh(age_k / w), σ(w_rᵀ H_k)] | 4 | DNC usage vector; confidence head |
| VoH | ρ(c) = σ(MLP([x_t + P o_t, c])), the same head scores each slot | 3 | learned KV retention score |
| release | r_k = gate(MLP([x_t + P o_t, H_k, age_k]) + b_r) | 3 (Belady) | DNC free gate; eviction |
| entry | g = gate(ρ(c) − max(τ, ρ_weakest)); the weakest slot is overwritten | 1, 3 | LSTM input gate; PBWM |
| hold | H_k unchanged unless loaded or released (exact latch) | 1 | LSTM forget gate pinned at 1 |
| readout | y = x + Attn(x, [R; H; s]) ; y += MLP(y) | 4 | cross-attention |

`gate(·)` is σ(·/temperature) during training (soft, differentiable) and a hard threshold at eval.

**How keyless are the slots?** The readout reaches slots through attention, so a clamped query still weights each slot ≈ 1/(w + K + 1): graded presence, not strict. Slots also feed the gates without a key (via the monitor and VoH heads). A strict variant adds `y += W_h · vec(H)` to the residual. Both are worth testing with the clamped-query test (`../04-evaluation/02-lesions-and-readouts.md` §2).

**Commit at the window edge.** The only candidate for a slot is the token state leaving the retention window, so content gets w steps in retention before it can be latched (PH5). A revision pass over the window (bidirectional within R) is the natural extension; the reference code does not implement it yet.

## 4. Why each part is there (the conventional argument)

- **Gated DeltaNet for S** because it is already the strongest linear-attention layer and is the same delta rule as Nagare's S. It gives large-capacity, cue-addressed storage at O(d²) memory.
- **A window for R** because sliding-window attention is cheap and is what makes the NB1 storage lesion survivable at D ≤ w.
- **Latched slots for H** because Core 1 says a gate is required and an exact latch is the simplest gate. Memory tokens (RMT) are the precedent; the HPT adds entry by value, explicit release and a monitor.
- **VoH and release heads** because 2026 KV-eviction work shows learned future-usefulness beats salience [V]. Making them heads lets you train them with labels, distillation or RL, and lesion them.
- **Monitor into the gates** because otherwise entry overwrites occupied slots at the birthday rate (HP-D P5), and because stale holds hurt agents [V].

## 5. Scaling it to an LLM

The reference is one block. At LLM scale:

```
embedding
  └─ N × [ hybrid layer: Gated DeltaNet (S) or sliding-window attention (R) ]   # the usual hybrid trunk
  └─ every M layers: slot layer
        - VoH head scores the token states leaving the window
        - K slot tokens (shared across layers or per group of layers)
        - every subsequent layer's attention includes the K slot tokens as extra keys/values
        - release + monitor heads
LM head
```

- K ≈ 4–64 slot tokens and w ≈ 512–4096 window at LLM scale are guesses [CONJ]; the brain/ number K ≈ 4 is for a single item type.
- Memory is O(L·(w + K)·d + L·d²), constant in sequence length.
- Initialise from a pretrained hybrid model (e.g. a Gated DeltaNet + SWA hybrid) and add slot layers as an elaboration (`../02-disciplines/14-evolutionary.md`), training the new heads first with the trunk frozen.

## 6. What it is not

- Not Nagare. It uses supplied modules and (optionally) supervised relevance labels, which is why Nagare declined this design (`docs/STATUS.md`). It is a conventional comparison arm and a source of prior art.
- Not a consciousness claim (`../02-disciplines/16-consciousness.md`).
- Not tuned. The smoke-test training run reduces retro-cue loss from 2.57 to 1.70 in 120 steps (chance 2.08); that only shows the gradient path works.

## 7. Predictions specific to this design

| Prediction | Test |
|---|---|
| storage lesion (kv_write_off) spares recall at D ≤ w and long-D recall of latched items; state_wipe abolishes both | NB1 in ML form |
| A-not-B Δ\* is finite for the slot-less arm (L1) and unbounded once latched slots are trained (L3) | DB1 |
| surprise-scaled β writes rare distractors into S while ρ keeps them out of slots | VoH R2 |
| sweeping τ, release bias, gate temperature gives inverted-U accuracy and named failure modes | `03-regimes-as-hyperparameters.md` |
| with Titans-style surprise gating applied to *slots* instead of S, predictable cued items are dropped (P2 bound) | arm swap on retro-cue |
