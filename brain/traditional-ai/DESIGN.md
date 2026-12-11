# DESIGN: the Held Present Transformer (HPT)

The main design and engineering document for `traditional-ai/`. It is the one place to read what we would build, why, how it is put together, how it is tested and in what order. The other files are the detail it links to.

| | |
|---|---|
| Status | **v0.1 design [SPEC]**, 2026-12-10 |
| Reference code | `code/hpt.py`: 5 smoke tests pass on CPU (`code/test_hpt.py`) |
| Relation to Nagare | the engineered reference and yardstick for Nagare's selection experiments (Nagare theory §7). Nagare still declines this machine as its own architecture; §14 records what Sprint 3b implies for it |
| Framework it implements | `../UNDERLYING-ANALYSIS.md` (the bounded present, five cores, one machine) |

---

## 1. Summary

The HPT is a sequence model with **bounded memory** and **four separate carriers**: storage S (a Gated DeltaNet matrix), retention R (a sliding window), K latched slots H, and a monitor o. Entry, hold, release and storage writes are **separate, named, learnable decisions**, each with its own head, its own training signal and its own lesion switch. Every part already exists in mainstream ML. What the HPT adds is putting them together so that brain/'s causal tests (storage vs presence, release failures, regime sweeps) can be run on a conventional model.

## 2. Problem

An agent acts now, but the right action depends on things no longer in its input. A full-context transformer avoids choosing what to keep by keeping everything until the window ends. That breaks down when:
- the episode is longer than the memory budget (long documents, long agent runs);
- the cue that would retrieve an item is gone by the time it is needed (no key at use);
- re-reading or re-calling a tool costs time or money.

In those cases a model must decide **what enters, how long it stays, when it leaves and how it is read** (`../UNDERLYING-ANALYSIS.md` §0–§1; ML framing in `01-core/01-bounded-present-in-ml.md`).

## 3. Goals and non-goals

**Goals**

| ID | Goal |
|---|---|
| G1 | memory use constant in sequence length |
| G2 | storage and presence held in separate carriers, each lesionable on its own |
| G3 | entry by learned value of holding (VoH), not by surprise or salience |
| G4 | release as its own operation with its own head and training signal |
| G5 | a monitor (occupancy, age, reliability) whose outputs feed the gates |
| G6 | trainable end to end with standard tools (backprop, optional RL) |
| G7 | every control exposed, so failure modes can be swept and diagnosed |

**Non-goals**

- Beating full-context transformers on recall when memory is unbounded. That is not the regime this is for.
- Biological realism: no spikes, local learning rules or modulators as chemistry.
- Any claim about consciousness or experience (`02-disciplines/16-consciousness.md`).
- Replacing Nagare.

## 4. Requirements

**Functional**

| ID | Requirement | Source |
|---|---|---|
| R1 | a held slot is exactly unchanged while its gate is closed, through any number of distractors | Core 1 (§3.1) |
| R2 | a slot can be overwritten in one step | Core 1 |
| R3 | storage writes are scaled by prediction error (surprise) | Core 3; Titans |
| R4 | slot entry compares the candidate's VoH with max(τ, weakest held VoH) | Core 3 (Belady under uncertainty) |
| R5 | release decided per slot from content, age and context | Core 3; computational psychiatry |
| R6 | candidates for slots come from the edge of the retention window (commit after w steps) | Core 5; phenomenology PH5 |
| R7 | readout reads retention, slots and a storage read together | Core 4 |
| R8 | the monitor's outputs are inputs to entry and release | HP-D P5; neuropsychology currency |
| R9 | lesion switches for each carrier and each gate | neuropsychology LPH |

**Non-functional**

| ID | Requirement |
|---|---|
| N1 | memory O(L·(w + K)·d + L·d²) per sequence, independent of length |
| N2 | soft (differentiable) gates in training, hard gates at evaluation |
| N3 | every result reported at matched parameter count and matched memory budget against the baselines in §9 |
| N4 | every gate decision is logged per step (trace) for analysis |

## 5. Architecture

### 5.1 Overview

```
 token x_t ─┬──────────────────────────────────────────────────────────────┐
            │                                                              │
            ├─► storage S (Gated DeltaNet)   write gain β ∝ σ(surprise)    │
            │        └─ read s_t = S q_t ───────────────────────┐          │
            │                                                   │          │
            ├─► retention R (last w states) ── candidate c_t ───┼──┐       │
            │     (oldest state leaves the window)              │  │       │
            │                                                   │  ▼       │
            │   monitor o (occupancy, age, reliability) ──► VoH head ─► entry gate
            │          ▲             │                          │  release head ─► release
            │          │             └──────────────────────────┤          │
            │      slots H (K latched vectors) ◄── load / hold / release   │
            │                                                   │          │
            └─► readout: x + Attn(x + P·o, [R ; H ; s_t]) → MLP ──────────► y_t
```

### 5.2 State

| Carrier | brain/ | Form | Shape | Implemented |
|---|---|---|---|---|
| storage | S | Gated DeltaNet fast-weight matrix | B × d × d | yes |
| retention | R | ring buffer, index 0 newest | B × w × d | yes |
| slots | H | K latched vectors + occupancy + age | B × K × d, B × K, B × K | yes |
| monitor | o | [occupancy, tanh(age/w), reliability] | B × 3K | yes |
| slow storage | — | pretrained weights | — | at LLM scale only |

### 5.3 Per-step dynamics

Order of operations inside `HPTBlock.step`:

| # | Step | Equation |
|---|---|---|
| 0 | optional wipe | lesion `state_wipe_at == t` zeroes R, H, occupancy, age |
| 1 | retention | c_t = R[w−1]; R ← [x_t, R[0:w−1]] |
| 2 | storage | k, v, q from x_t; α = σ(W_α x); ε = v − αSk; β = β₀σ(a‖ε‖² + b); S ← αS + β ε kᵀ |
| 3 | storage read | s_t = S q_t |
| 4 | monitor | o = [occ, tanh(age/w), σ(w_rᵀH)], read from the slots before this step's changes |
| 5 | context | ctx = x_t + P·o |
| 6 | VoH | ρ(c) and ρ(H_k) from one head on [ctx, item]; empty slots get ρ = 0 |
| 7 | release | r_k = gate(MLP([ctx, H_k, age_k/w]) + b_r); released slots are zeroed |
| 8 | entry | the weakest slot (softmin of ρ in training, argmin at eval) is overwritten if gate(ρ(c) − max(τ, ρ_weak)) |
| 9 | hold | all other slots are left exactly as they were: H ← H(1 − L) + L·c |
| 10 | readout | y = x + Attn(LN(ctx), [R; H; s_t] + type embeddings); y += MLP(y) |

gate(z) = σ(z / gate_temp) in training, 1[σ(z / gate_temp) > 0.5] at eval.

### 5.4 Component responsibilities

| Component | Owns | Does not own |
|---|---|---|
| storage S | large-capacity, cue-addressed memory; learning from surprise | deciding what is held |
| retention R | the just-past in order; a w-step revision period before commit | long holds |
| slots H | keyless (or nearly keyless, §11) holds of a few items | capacity; compression |
| VoH head | scoring candidates and held items by expected future use | releasing |
| release head | ending holds (done, stale, displaced) | entry |
| monitor | the system's estimate of its own holds | acting directly on output |
| readout | combining all carriers into the output | memory decisions |

### 5.5 Scaling to an LLM

A hybrid trunk (Gated DeltaNet layers + sliding-window attention layers), with a slot layer every M layers. Slot tokens are added as extra keys and values to every later layer. Start from a pretrained hybrid, freeze it, train the slot layers and heads, then unfreeze at low learning rate. Detail: `03-architecture/01-held-present-transformer.md` §5.

## 6. Interfaces (`code/hpt.py`)

```python
HPTConfig(d=64, K=4, w=8, n_heads=4, beta0=1.0, gate_temp=0.1, tau=0.5)

Lesions(kv_write_off=False,     # no storage writes (H.M.-type)
        state_wipe_at=None,     # zero R, H, occupancy, age at step t (K.F.-type)
        gate_open=False,        # entry forced to 1 (capture)
        gate_stuck=False,       # entry 0 and release 0 (perseveration)
        evict_off=False,        # release head disabled
        monitor_off=False)      # monitor features zeroed before the gates

HPTState(S, R, H, occ, age, trace)

HPTBlock(cfg)
  .init_state(B, device) -> HPTState
  .step(x_t, state, t, lesions, override=None) -> (y_t, state)
  .forward(xs, lesions=None, state=None, overrides=None) -> (ys, state, traces)

HPTModel(vocab, cfg)            # embedding -> HPTBlock -> LM head
  .forward(tokens, lesions=None) -> (logits, state, traces)
```

- `override` (per step, for tests and oracle arms): keys `entry` (B,), `release` (B,K), `rho_c` (B,), `rho_slots` (B,K). `overrides` maps step index → override dict.
- `trace` keys per step: `surprise`, `beta`, `rho_c`, `rho_slots`, `entry`, `release`, `reliability`.
- Train/eval mode switches soft vs hard gates (`model.train()` / `model.eval()`).

## 7. Training

| Phase | Data | Trunk | Heads | Label source for VoH / release |
|---|---|---|---|---|
| 0 synthetic | CWM, SG-G4, DB1, AB2 generators; curriculum C0–C7 | trainable | trainable | generator ground truth; oracle cues faded |
| 1 elaboration | general text | frozen pretrained hybrid | slot layers + heads | distilled from a full-context teacher's future attention (TRIM-KV-style); Belady labels offline |
| 2 joint | text + long documents | low LR | continue | same |
| 3 RL | long-horizon agent tasks with costly re-reads | low LR | RL on entry/release | reward − slot cost |

Losses: L_LM + λ₁L_VoH + λ₂L_release + λ₃L_mon + β·Σocc (+ L_RL in phase 3). Only L_LM is wired in the reference code. Detail: `03-architecture/02-training-recipe.md`.

## 8. Controls and failure regimes

| Control | Code | Too low | Too high |
|---|---|---|---|
| entry threshold τ | `cfg.tau` | capture by salience, churn | nothing enters |
| barrier / gate sharpness | `cfg.gate_temp` | sharp, saturated, hard to update | leaky, noisy holds |
| release threshold | `release_bias` | premature release | rumination, repetition |
| surprise gain | `surprise_w`, `beta0` | ignores input in storage | writes noise |
| occupancy cost β | (training loss) | holds everything | holds nothing |
| window w | `cfg.w` | no retention or revision | slots never needed |
| reset threshold κ | not implemented | resets too often | stale holds |

The prediction is an inverted U for each control, with the named symptom at each end. Sweep protocol and deployed-model diagnosis: `03-architecture/03-regimes-as-hyperparameters.md`.

## 9. Verification

**Levels**

| Level | What | Where | Status |
|---|---|---|---|
| V0 unit | shapes, gradients reach every parameter, exact latch through 64 distractors, one-step update, lesions, eviction order, loss falls | `code/test_hpt.py` | **5/5 pass** (2026-12-10) |
| V1 mechanism | brain/ standalone smoke tests: CWM S1–S2, PSY-R S1–S3, HPM-RS S1–S4, RPB S1–S3, VSA-slot, CHS | `../SPECS.md` | not run |
| V2 battery | EL rungs L0–L6 on NB1, DB1, B1, AB2, chain(k), LB1 with PSY-R readouts | `02-disciplines/14-evolutionary.md`, `04-evaluation/01-benchmark-map.md` | not run |
| V3 causal | clamped-query presence test; NB1 lesion pair with null control and Crawford–Garthwaite statistics | `04-evaluation/02-lesions-and-readouts.md` | not run |
| V4 scale | elaborated hybrid LLM on RULER / BABILong modified (no key at use, capped memory, priced re-reads) | `04-evaluation/01-benchmark-map.md` | not run |

**Baselines (matched parameters and memory):** full-attention transformer (ceiling); capped KV cache with H2O / SnapKV; learned eviction (TRIM-KV-style); Gated DeltaNet + SWA hybrid without slots; RMT memory tokens without VoH, release or monitor; Titans-style surprise-gated memory.

**Acceptance for v1.0 of this design**

| ID | Criterion |
|---|---|
| A1 | NB1 classical double dissociation (storage lesion vs state wipe) with the null control at ≤ α |
| A2 | DB1: finite Δ\* without slots (L1–L2), Δ\* beyond the test range with trained slots (L3+) |
| A3 | VoH AUC > 0.9 on AB2; rare surprising distractors get high β and low ρ |
| A4 | no regression across EL rungs (≥ rung − 2%) and each capacity attributed to its rung |
| A5 | inverted U for τ, gate sharpness and release bias |
| A6 | beats every baseline at matched memory on at least one no-key, capped-memory task, over ≥ 5 seeds |

A6 is the one that justifies the design. If no baseline is beaten, the HPT remains a diagnostic tool, not a model to scale.

## 10. Milestones

| M | Deliverable | Exit criterion |
|---|---|---|
| M0 | reference block + unit tests | V0 green (**done**) |
| M1 | task generators (CWM, DB1, AB2, SG-G4) + PSY-R + lesion harness on the reference model | generator S1 tests at 100%; PSY-R recovers synthetic d′ within ±0.05 |
| M2 | auxiliary losses (VoH, release, monitor, occupancy cost); reset detector κ | heads train on synthetic labels; A3 |
| M3 | EL ladder at small scale with matched budgets; regime sweeps | A1, A2, A4, A5 |
| M4 | chunked parallel scan; distilled VoH labels; elaboration of a pretrained hybrid | A6 on modified RULER / BABILong |
| M5 | RL phase on costly-re-read agent tasks | learned hold-vs-resample boundary tracks the analytic one (CL `look`) |

## 11. Risks and open questions

| Risk / question | Why it matters | Mitigation |
|---|---|---|
| slots are only graded-keyless (read through attention) | may fail the strict presence test | test a strict variant: y += W_h·vec(H) |
| the distillation teacher has unbounded memory and over-values recomputable items | VoH learns the wrong target | RL correction in phase 3; mask-loss labels instead of attention mass |
| soft gates in training ≠ hard gates at eval | train/test mismatch | anneal gate_temp; straight-through estimator |
| gains come from extra parameters, not mechanism | false attribution | matched budgets (N3); EL attribution test |
| step-by-step loop is slow | blocks scale experiments | chunked scan as in Gated DeltaNet / Mamba kernels (M4) |
| continuous vs discrete slots | metric content may need ring slots | complex-valued slot channel (CHS form, `02-disciplines/08-comparative-cognition.md`) |
| integration (one resultant from many slots) has no formal treatment | ties to H2b and Spaltung | measure slot-pair interaction terms in attribution |

## 12. Decisions

| Date | Decision | Reason |
|---|---|---|
| 2026-12-10 | Gated DeltaNet for storage | same delta rule as brain/'s S; strongest linear-attention layer; already a Nagare Sprint 3 baseline |
| 2026-12-10 | candidates enter only from the window edge | commit after revision (PH5); makes the retention-vs-slot split testable |
| 2026-12-10 | release is a separate head | release failures are separate syndromes (rumination, OCD); Belady labels are free offline |
| 2026-12-10 | one VoH head scores candidates and held items | puts both on one scale, as the entry rule requires |
| 2026-12-10 | surprise scales storage writes only | P2: surprise gates shut out holding writes |
| 2026-12-10 | soft gates in training, hard at eval | differentiable training, exact latch at test |

## 13. Document map

| Need | File |
|---|---|
| ML background | `00-primer/01` … `05` |
| storage vs presence in a transformer | `01-core/01-bounded-present-in-ml.md` |
| the five cores, ML evidence and gaps | `01-core/02-five-cores-in-ml.md` |
| per-discipline translation | `02-disciplines/01` … `17` |
| architecture detail | `03-architecture/01-held-present-transformer.md` |
| training detail | `03-architecture/02-training-recipe.md` |
| regime sweeps and diagnosis | `03-architecture/03-regimes-as-hyperparameters.md` |
| benchmark mapping | `04-evaluation/01-benchmark-map.md` |
| lesions and readouts | `04-evaluation/02-lesions-and-readouts.md` |
| references | `sources.md` |

---

## 14. Revisions from Nagare Sprint 3b (2026-12-10) [DEV evidence, seeds 100–102]

This section adds what the Nagare medium experiments say about the HPT. The decisions in §12 stand; the claims below change what the HPT is tested for. Source: `docs/current/Nagare-RDM-Theory.md` §4.4–§4.6 and §7; `docs/archive/2026-12-11-pre-core-nagare/Nagare-RDM-01-Development-Report.md` §9.8.

**1. The four-capability split is confirmed, and the failure sits where §5.4 puts the slots.** Nagare's delta-rule medium stores every pair (answers outside the store ≈ 0.00 at P = 2–8), retrieves on a key (requery 1.00) and applies operators correctly. It fails at **selection**: with no key at use, the queried pair is chosen at 0.59 / 0.39 / 0.30 / 0.18 / 0.13 for P = 2 / 3 / 4 / 6 / 8, near chance from P = 3. Storage S does not need help; the "slots H: keyless holds" row of §5.4 is the component the evidence asks for.

**2. Release is first-order, not a refinement.** On a reselection task (query a, then query b, then use) the medium answers current and stale at chance, and models never trained on reselection answer the stale item 0.68 of the time. A separate release head (§12) is justified by this, not only by the clinical analogies.

**3. Storage alone fails the HPT's target tasks.** Gated DeltaNet (the HPT's S) fails Nagare's distract(16) at 0.10–0.14 after a learning-rate and length sweep, with one and with two layers. One layer cannot carry the queried key to the operator step. **Prediction:** any HPT win on no-key tasks comes from H, not S, and the lesion pair in V3 should show it (wipe H → chance on distract; lesion S → loss of binding).

**4. Relevance timing alone does not help writes into storage.** Writes into S gated by an oracle "query just answered" signal score the same as identical writes at random times (0.77 vs 0.77). For the HPT this argues that the value-of-holding head matters *only* because it gates a separate carrier; feeding ρ into S's write gate (an obvious shortcut) is predicted to do nothing.

**5. A slot-free competitor now exists: the now-key.** Nagare writes the current item into the same matrix under a learned constant key c with the delta rule, and reads (W+S)c back every step. A delta write replaces what was under c, so release is an overwrite. First result, with oracle write timing: selection 0.86 / 0.67 / 0.51 at P = 2 / 3 / 4 (medium without it: 0.59 / 0.39 / 0.30). With random timing or a learned gate it falls back to the baseline, and it perseverates rather than releases (stale answers 0.56–0.81 zero-shot). So the now-key needs the same two things the HPT gives its own heads: an entry signal (VoH) and a release operation. See `Nagare-RDM-Theory.md` §4.4 for the full table. **Comparison to run:** HPT with K = 1 and an oracle entry signal against the now-key on mixed-P distraction and reselection. Equal within 0.05 → at this scale slots add nothing beyond one extra key in S. HPT ahead → the gap is the price of one carrier.

**6. Stability is not holding.** The medium's fast state settles into one contracting attractor (spectral radius 0.87–0.94) that erases item identity; a content-neutral ping recovers nothing (0.13–0.17), while the key recovers everything. For the HPT's latched slots this is a reminder that "exact latch through 64 distractors" (V0) is protection, and the monitor should report a slot's *decodability*, not only its age.

**New acceptance criterion.** A7: HPT-K1 with oracle entry solves mixed-P distraction (P = 2–8) and reselection at ≥ 0.90 on fresh seeds. If it does not, the slot interface, not the medium, is the bottleneck.
