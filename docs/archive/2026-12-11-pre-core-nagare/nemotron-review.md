# Nemotron Review: Nagare / RDM Executive Summary

**Project:** Nagare — Reflexive Dynamical Medium (RDM) theory + RDM-01 implementation  
**Review date:** 2026-12-10 (post Sprint 3b / Sprint 4)  
**Scope:** Everything that needs to be updated, fixed, rearchitected, optimized, or re-derived.  
**Status label:** [DEV] = development seeds 100–102, never evidence; [PRED] = untested prediction.

---

## 1. Bottom Line (executive)

Nagare's core works. The single, clean, measured failure is **selection**: with no key at use, the right stored item is picked at chance from P=3 onward (0.59 / 0.39 / 0.30 / 0.18 / 0.13 at P = 2 / 3 / 4 / 6 / 8). Storage, addressing, and utilization all work at every P and D.

The "now-key" (A2Nr) fixes **holding** with oracle timing (selection 0.86 / 0.67 / 0.51 at P = 2 / 3 / 4) but cannot **release** — it perseverates on the stale item. **Relevance** (when to write without oracle labels) is unsolved: A2T = A2Tshift = 0.77 (timing adds nothing), and A3d (modulator reads own drive) learns nothing in 1,500 steps.

**The review's verdict:** representation is not the failure; the **transition** is. Every improvement should be judged against whether it moves selection off chance at P≥3 without breaking binding (1.000 at P=8).

---

## 2. Project Structure (current state)

| Path | Role | Status |
|---|---|---|
| `nagare/rdm/medium.py` | RDM-01: z activity, S fast synapses (sparse local graph), m modulators; every arm is a flag | Implemented; ~464 lines |
| `nagare/rdm/tasks.py` | Task suite: binding, distract, chain, reselect, bindperm, distractPmix, distractmix | Implemented; 22-token vocab |
| `nagare/rdm/probes.py` | tag_margin, pointer_swap, basin, compute | Implemented |
| `nagare/experiments/suite.py` | smoke / dev / confirm entry point | Implemented |
| `nagare/experiments/nowcausal.py` | Eval-time causal interventions (release decomposition) | Implemented |
| `nagare/experiments/curriculum.py` | Distract→reselect fine-tuning curriculum | Implemented |
| `nagare/experiments/heldpresent/` | HPT (Held Present Transformer) reference | Partial |
| `nagare/tests/` | Unit tests (16 passing) | Implemented |
| `nagare/results/` | jsonl rows, logs, checkpoints | ~60 files |
| `docs/current/Nagare-RDM-Theory.md` | Core theory (living doc) | 737 lines |
| `docs/current/Nagare-Sprint3-Review.md` | Sprint 3 review + 3b results | 257 lines |
| `docs/current/nagare-dfo-v0.3.html` | DFO spec: C = A ⊙ M ⊙ G communication organization | v0.3 spec |
| `docs/current/Multiscale Recurrent Neural Dynamics.md` | MAPD framework (reviewed, adopted 4 defs) | Reference |
| `docs/current/Held-Present-Discrete-Design.md` | HP-D v0.1: latch + relevance gate | Reference |
| `docs/current/Nagare-Organizational-Indicators-Framework.md` | OIF measurement | Reference |

**Key arms (from `medium.py` `ARMS`):**
- A0/A1/A2 — activity / Hebbian / delta write (A2 = primary reference)
- A3s — surprise-gated delta write
- A2T / A2Tdir / A2Tanti / A2Trand / A2Tshift / A2Tl — retrieval-tag write controls
- A2N / A2Nl / A2Nshift — now-key **write only** (no read)
- **A2Nr / A2Nrl / A2Nrshift — now-key write + read** (the fix candidate)
- **A2G / A2Gshift / A2Gl — gated sample-and-hold** (one gate opens write, closes read)
- A2-frozen — W, φ, μ at random init; only encoder/decoder/scalar gains trained
- D0–D6 / P0 / P2 — DFO communication track (comm = none / static / edge / edge_rec)

---

## 3. What Works (evidence-backed)

### Binding & capacity (Stage 01 — passes)
| Test | A2 | A3s | GDN | GRU |
|---|---|---|---|---|
| binding(8) pair-correct | **1.000** | **1.000** | **1.000** | — |
| train P=2–4, test P=8 | **0.92–0.94** | 0.85–0.91 | 0.47–0.98 | — |
| recall 120 → 240 | **1.000** | **1.000** | — | — |

- The write rule, not extra state, does the work: state-matched A0@576 fails (≈0).
- Binding is a property of the local law: A2-frozen binds perfectly (1.000) with W, φ, μ at random init.
- **Web backing:** Fast-weight / delta-rule networks store key→value associations via online error-correction updates (DeltaNet, Schlag et al. 2021; Irie et al. 2022; Gated DeltaNet 2024–2026). The delta rule performs one step of online SGD on associative memory error, enabling targeted overwrite rather than pure Hebbian accumulation.

### Storage, addressing, utilization (Sprint 3b)
- **Storage:** out of store ≈ 0.00 at every P (2–8) and D (0–64). Every error is a stored value of the wrong pair.
- **Addressing:** requery = 1.00 (key retrieves its value perfectly).
- **Utilization:** value-changed swap → donor-following 0.01 (operator applied to what was selected).

### The tag exists but is weak
- Swapping the post-retrieval increment I transfers **which pair** is answered (donor-following 0.60–0.64 at P=2) but never the value (0.01).
- The pointer is latent (survives 120 input-free steps), distributed (no small subspace), and hurt by content not time.
- **Web backing:** Activity-silent working memory is stored as short-term synaptic plasticity traces (Mongillo et al. 2008; Stokes 2015; Masse et al. 2019). Synaptic traces maintain information without persistent firing, read out by context-dependent response at retrieval.

---

## 4. What Fails (the core bottleneck)

### Selection — near chance from P=3
| P | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| A2 | 0.59 | 0.39 | 0.30 | 0.18 | 0.13 |
| 1/P (random among stored) | 0.50 | 0.33 | 0.25 | 0.17 | 0.125 |

- At P ≥ 4, A2 falls to exactly 1/P. The tag is gone.
- Tag-margin model is **falsified** in the faster-collapse direction (predicts 0.59/0.43/0.34/0.24/0.19; observed 0.59/0.39/0.30/0.18/0.13).
- The pointer is diffuse: separates ~1 competitor, carries little beyond that, most of I lies outside both pairs' storage footprints.
- **Web backing:** Working memory capacity is limited (~3–5 chunks; Cowan 2001). Selection from among held items is an attention/selection problem (Oberauer 2009). Competition among held items degrades each as load increases (Oberauer & Kliegl resource/slot theories).

### Reselection — complete failure
- A2 and A3s land at chance between current and stale (P=2: 0.49 vs 0.51).
- Zero-shot, untrained-for-reselection checkpoints perseverate on stale pair (0.68 stale).
- **No release operation exists**; end-to-end gradient does not produce one in 1,500 steps.
- **Web backing:** WM gating models require selective input gating (update) AND shielding (maintenance), plus a release/flush when items lose relevance (Braver & Cohen 2000; Frank et al. 2001; O'Reilly & Frank 2006). RECOLLECT (2025) learns to flush memory at end of trial to prevent interference.

### Composition (held-out) — fails
- `bindperm` held-out pairs: 0.32–0.33 (A2 and A3s alike). chain(4): 0.52–0.61.
- Chain improves only when intermediate results are written into S as new associations (§8.5 second branch).

### Clean-up / basins — negative
- One contracting attractor (ρ 0.87–0.94), content-erasing. A neutral ping recovers nothing (0.13–0.17). The key recovers 1.00.
- **Web backing:** A single contracting attractor (Lipschitz L < 1) shrinks all trajectories together, erasing what distinguished them. Multiple attractors are needed to hold multiple items (Hopfield-type attractor networks; content-relative stability criterion).

---

## 5. Web-Research-Backed Concepts (citations for each major idea)

### 5.1 Fast weights / delta rule = the core write law
- **DeltaNet / Gated DeltaNet:** recurrent state as fast-weight matrix updated by delta rule at every timestep; gating adds adaptive forgetting/weight decay on fast weights (Schlag et al. 2021; Gated DeltaNet 2024–2026; Kimi Delta Attention).
- **Gated DeltaNet-2 (2026):** decouples erase gate bₜ and write gate wₜ — directly relevant to Nagare's "read off during write window" and "separate hold vs switch rates" recommendations.
- **Relevance to Nagare:** Validates the delta write on S. Suggests decoupling erase/write gates as a concrete mechanism for release.

### 5.2 Activity-silent working memory = synaptic traces
- **Mongillo, Barak & Tsodyks (2008):** items held by short-term synaptic facilitation, reactivated by nonspecific readout.
- **Stokes (2015), Masse et al. (2019):** "silent WM" — synaptic traces, not persistent firing.
- **Relevance to Nagare:** Validates storing in S (synaptic state) rather than z (activity). Explains why A2's z contracts to one state (content-erasing) while S holds the item.

### 5.3 Three-factor learning / eligibility traces = relevance mechanism
- **Frémaux & Gerstner (2016), Xie & Seung (2004), Legenstein et al. (2008):** three-factor rule Δw = η · M(t) · e(t), where e is an eligibility trace (local pre/post co-activation flag) and M is a third factor (dopamine, novelty, surprise, reward).
- **Relevance to Nagare:** A3e (eligibility trace + third factor) is the principled path to learned relevance without oracle labels. The QUERY token or a local match signal at retrieval is the candidate third factor rₜ.

### 5.4 Kalman / RLS = optimal gain for the write law
- **Recursive Least Squares = Kalman filter special case:** optimal gain sets noise-to-uncertainty ratio ρ = R/p, not raw surprise scale.
- **Normalized LMS:** stability for any 0 < η < 2 when normalized by input energy.
- **Relevance to Nagare:** Theory §4.3 already derives this (A3k, proposed but untested). Surprise is evidence about both uncertainty and noise; high surprise at low uncertainty should close the gate — a pure surprise gate cannot make this split.

### 5.5 Gating / selection = input gate + output gate + release
- **Braver & Cohen (2000), Frank et al. (2001), O'Reilly & Frank (2006):** PFC-BG gating; gate closed by default for robust maintenance, opened to update.
- **RECOLLECT (2025, PLOS One):** single learnable memory gate; learns to flush at end of trial.
- **Reference-back / task-switching literature:** gate opening and closing are distinct operations with measurable switch costs.
- **Relevance to Nagare:** Directly supports adding an explicit release/clear head (like HPT's release head) separate from the holding read. Release is not emergent from the delta rule alone.

### 5.6 Sample-and-hold / slots = the held-present pattern
- **Baddeley's WM model; Cowan's embedded processes; Oberauer's focus of attention:** held item is a privileged part of storage, not a separate buffer.
- **HPT (Held Present Transformer, Nagare's engineered reference):** K latched slots with entry gate (value of holding) and release head.
- **Relevance to Nagare:** The now-key tries to use one carrier (S) for both pair storage and the current-item pointer, paying crosstalk. HPT separates carriers. The comparison (HPT-K1 vs A2Nr) is already in the roadmap.

### 5.7 Working memory capacity limits
- **Cowan (2001):** ~4 chunks core limit.
- **Oberauer & Kliegl:** slot vs resource competition; more items → more degradation.
- **Relevance to Nagare:** Explains why the tag collapses from P=3 onward and why mixed-P training lowers P=2 (0.70 → 0.59). A mechanism whose capacity grows with P is needed.

---

## 6. Improvements — Incremental Fixes (within current framework)

Priority order. All are already flagged in theory §7.4 / §4.4 / §8.

### 6.1 Fix release / perseveration (first-order, do this week)

**Root cause (derived §4.4):** slot linearizes to hₜ₊₁ = (1 − η′(1−α))hₜ + η′r_new. Holding needs α → 1 (read regenerates state); switching needs η′(1−α)k ≳ 1. One α cannot do both — switch time grows as 1/(1−α).

**Normalization defect caps replacement at ~40%:** now-write normalized by global 1+‖c‖², but each row sees only 8 neighbors → per-step replacement η′ᵢ ≈ 0.12; one 4-step window replaces at most 1 − (0.88)⁴ ≈ 0.40.

**Fixes:**
1. **Switch the read off during the write window** (theory §7.4 item 1). Target: stale ≤ 0.10 at P=2.
2. **Per-row NLMS normalization** for the now-write, matching the main delta rule's 1 + ‖z_N(i)‖², so ρ is the exact per-row replacement fraction. Removes the 40% cap.
3. **Dual-rate slot:** separate read gain β_hold from write rate η_switch, or an explicit release gate that zeroes the read during the write window.
4. **Write the input-driven state, not a re-read of the old slot** — breaks the read→write feedback loop causing perseveration (nowcausal.py: "write target without this step's read" refutes the one-step form of the loop).

### 6.2 Fix relevance without oracle labels (Q2, next 2 weeks)

**What fails:** A2T = A2Tshift = 0.77; A3d learns nothing in 1,500 steps. What partially works: A3sF (oracle-floored surprise gate) = 0.61. For the now-key, timing matters (A2N 0.69 vs A2Nshift 0.53 at P=2).

**Fixes:**
1. **Revisit A3e (eligibility trace):** deferred because A3d gave nothing to build on, but the target is now clearer — a local match signal at retrieval, or the QUERY-token drive, as the third factor rₜ. The QUERY token is known, so a "query detector" opening a k-step relevance window is tractable with no oracle label.
2. **η₀ floor:** learned baseline write rate for predictable-but-needed content (theory §4.3 defines familiar re-binding and count tasks). If these pass only with η₀ > 0, the gate is regulation not selection — a real finding either way.
3. **Fade the oracle over training** using brain/developmental/ C0–C7 curriculum, with longer runs, before adding any new mechanism.

### 6.3 Fix selection scaling beyond P=2

- Train on **mixed P** (distractPmix exists but lowered P=2 from ~0.70 to 0.59 — mixed-P training is necessary but not sufficient).
- Optimize c's structure (sparse, orthogonal to stored keys) to reduce crosstalk ∝ 1/√N.
- The now-key is P-independent in isolation (§4.4 derivation) but crosstalk kills it at P=6/8.

---

## 7. Rearchitectures — Structural Changes

### 7.1 Add a second carrier (slots) — the HPT lesson (decide after HPT-K1 vs A2Nr)

| | HPT slots | Nagare now-key (A2Nr) |
|---|---|---|
| carrier | separate vectors H, copied in once | same S, written under c |
| protection | exact: untouched unless entry/release fires | approximate: c's entries also written by pair storage |
| release | separate head | overwrite by next write under c |
| items current at once | K | one per now-pattern |

**Recommendation:** Run HPT-K1 vs A2Nr with oracle entry on mixed-P distraction and reselection (already Sprint 4 item 2). If HPT wins by >0.05, add a small set of latched slots as a **dedicated selection carrier** — not the whole architecture, but a second protected carrier that the now-key writes into. This addresses "protection is approximate" and "release is overwrite."

**Web backing:** HPT's slot + release head pattern maps to PFC-BG gating models (input gate + output gate + release). RECOLLECT shows a learnable gate can flush memory to prevent interference.

### 7.2 Integrate DFO as the RDM-02 communication layer

DFO spec (nagare-dfo-v0.3.html): Cₜ = A ⊙ Mₜ ⊙ Gₜ (structure A, memory M = W+S, communication G via edge logits r, gain budget).

RDM-02 (§9.1): Cₜ = A ⊙ (W+Sₜ) ⊙ G(mₜ) — prediction ungated, dynamics gated, block-level content-free gain first.

**Recommendation:** Make DFO arms D0–D6 the empirical ladder for RDM-02's communication regulation. Run the 2×2 factorial (unpartitioned vs fixed-population topology × fixed vs adaptive gain) per §6, with **presence (transplant)** as the Stage-2 gate for every arm.

### 7.3 Make release an explicit operation

The hold criterion (§8.5) requires persistence + protection + **releasability**. A2 fails releasability. Add:
- A **clear/reset head** for the slot (like HPT's release head), separate from the holding read.
- An **anti-perseveration write**: during the switch window, write the new input-driven state, not a re-read of the old slot.

---

## 8. Optimizations — Compute & Performance

Current numbers (batch 64):
- A2: 24.6k FLOPs/step, 0.34–0.39 ms/step
- A3s: 32.8k FLOPs/step, 0.43–0.47 ms/step
- State: 576 (D0-S) → 1,088 (D2-S) → 1,152 (D4–D6-S) evolving scalars
- Full BPTT activation memory at L=140, 1,152 FP32 scalars → ~39.4 MiB for state snapshots alone, more with gate MLP intermediates and autograd

| Issue | Fix | Priority |
|---|---|---|
| `comm_gain` builds dense (B, N, N) G matrix | Keep G sparse — only E=512 entries; O(B·N²) waste | **High** (free fix) |
| `eff(S)` returns dense (B,N,N) (W+S)A | Keep edge-indexed (e_i, e_j) throughout; sparse matvec already used in `fast()` | **High** |
| Full BPTT through 140 steps | Gradient checkpointing; truncated BPTT as separate arm | Medium |
| Mixed precision | Try BF16 on CPU to halve activation memory | Medium |
| Parameter counting | Already good — W counts only live entries (2,633 of 6,217) | Maintain |

**Scaling rule (from §6):** scale to 128/256/512 only after small-scale evidence.

---

## 9. New Math to Derive (open formal questions)

These convert exploratory findings into principled design.

### 9.1 Now-key crosstalk / capacity bound
Derive steady-state error of slot h = (W+S)c under repeated now-writes competing with pair writes. Crosstalk ∝ c's overlap with stored keys (~1/√N for random c). Derive exact bound on P for which now-key remains P-independent; optimize c (sparse, structured, orthogonal to key subspace) to maximize capacity.

### 9.2 Release/switching Pareto frontier
From hₜ₊₁ = (1 − η′(1−α))hₜ + η′r_new:
- Holding needs α → 1; switching needs η′(1−α)k ≳ 1
- Derive achievable region: which (α, η′, k) triples give holding ≥ 0.95 **and** switching ≥ 0.90?
- Yields a principled dual-gate/dual-rate design rather than sweeping β empirically.

### 9.3 Single-slot selection bound, generalized
Theory §4.3 derives: when needed item is independent of past, surprise-only gate keeps item with probability ≤ 1/V + 1/(D+1). Generalize to now-key: bound when relevance is known (oracle)? When learned? Tells how far any relevance mechanism can possibly go.

### 9.4 Kalman-form gate (A3k, proposed, untested)
Theory §4.3 derives optimal gain from Kalman/RLS: η sets noise-to-uncertainty ratio ρ = R/p, not raw surprise. Derive exact isotropic update; test. Connects surprise gating to principled estimation; directly addresses Q2.

### 9.5 Content-relative stability / multiple attractors
A2 has one contracting attractor (ρ 0.87–0.94) that is content-erasing. Derive conditions for multiple attractors in a delta-written tanh medium: what structure in S creates item-separated basins? Multiscale framework's content-relative stability criterion (irrelevant perturbations leave decoded content unchanged) gives the test.

### 9.6 Closure test for the pointer (MAPD §6, theory §10)
q = Ψ(X) is a higher-order variable when Ψ(Φ_τ(X,u)) ≈ f(Ψ(X), u). Derive testable criterion for whether the pointer ("which stored item is current") closes on itself. If yes, tag is a first higher-order variable; if not, selection remains one-shot bias.

### 9.7 RDM-02 population-level conditions
Derive when block-level content-free gain G_rs suffices for reselection vs when per-edge gain (M3e) is needed. Prediction (a): M1 ≈ M0 on every task. Prediction (b): only arms with G can reselect, and only if corr(g_rs, η) is negative at the switch (old influence closes while plasticity stays high).

---

## 10. Files to Update / Checklist

| File | What to update |
|---|---|
| `docs/current/Nagare-RDM-Theory.md` | §4.4: add release as explicit operation; §4.3: add A3e/η₀ floor results; §9.1: RDM-02 M0–M3 results; §11: update Q2 (relevance) and Q8 (release) status |
| `docs/current/Nagare-Sprint3-Review.md` | §7.4: mark item 1 (release fix) as in-progress; add nowcausal findings |
| `docs/current/nemotron-review.md` | This document — keep as living executive summary |
| `nagare/rdm/medium.py` | Per-row NLMS for now-write; read-off-during-write-window switch; sparse G in comm_gain |
| `nagare/experiments/nowcausal.py` | Add dual-rate / release-gate arm variants |
| `nagare/experiments/curriculum.py` | Oracle-fade schedule for learned relevance |
| `nagare/tests/` | Add tests for per-row NLMS, sparse G, release gate |

### Release checklist (from DFO spec, adapted)
- [ ] Native A2 code and generator parity verified
- [ ] Per-row NLMS now-write unit-tested (ρ exact fraction replaced)
- [ ] Sparse G in comm_gain (no dense B×N×N matrix)
- [ ] Read-off-during-write-window switch tested
- [ ] Release gate / clear head prototyped
- [ ] HPT-K1 vs A2Nr run on mixed-P distraction + reselection
- [ ] RDM-02 M0–M3 + 2×2 factorial run, presence as Stage-2 gate
- [ ] Preregister A2Nr vs A2 selection curve (P=2–4, D=16) on 10 fresh seeds

---

## 11. Recommended Order of Work

| Phase | Timeline | Work | Success criterion |
|---|---|---|---|
| **1** | This week | Per-row NLMS now-write + read-off-during-write-window; sparse G fix | Stale ≤ 0.10 at P=2; no compute regression |
| **2** | Next 2 weeks | HPT-K1 vs A2Nr on mixed-P distraction + reselection | Decide: one carrier or two |
| **3** | Next month | RDM-02 M0–M3 + 2×2 factorial; presence (transplant) as gate | M3/M4 learn reselection or credit-assignment gap confirmed |
| **4** | Ongoing | A3e / η₀ floor for learned relevance; oracle fade curriculum | Relevance learned without oracle labels |
| **5** | Gate | Preregister A2Nr vs A2 (P=2–4, D=16) on 10 fresh seeds | Stage 02 first confirmatory candidate |

---

## 12. Guiding Principle (from the theory docs)

> **Principles are frozen; equations are not.** Each equation is one candidate form of a principle and can be replaced.

The reduction claim (§1): memory, context, holding, composition, clean-up, and decision are **one loop in one nonlinear medium**, not several mechanisms sharing a vocabulary. Every rearchitecture should be tested against H1–H4 (§8.5):
- **H1** shared adaptation law (one local write law)
- **H2** shared representation (storage/holding/clean-up in same synapses)
- **H3** architectural advantage (matched models don't equal/beat it)
- **H4** emergent organization (capabilities not supplied)

**The binding works. The selection fails. The release is unsolved. Everything else is commentary on this one bottleneck.**

---

## 13. Web Research Sources (backing the concepts)

| Concept | Source | Relevance |
|---|---|---|
| Fast weights / delta rule / DeltaNet | Schlag et al. 2021; Gated DeltaNet 2024–2026; Kimi Linear Attention | Validates delta write on S as fast-weight memory |
| Gated DeltaNet-2 (erase/write decoupling) | arXiv:2605.22791 (2026) | Direct basis for read-off-during-write + separate hold/switch rates |
| Activity-silent WM / synaptic traces | Mongillo et al. 2008; Stokes 2015; Masse et al. 2019; PLOS Comp Bio 2021 | Validates S (synaptic) storage over z (activity) storage |
| Three-factor learning / eligibility traces | Frémaux & Gerstner 2016; Xie & Seung 2004; Gerstner et al. 2018 | Basis for A3e learned relevance without oracle labels |
| Kalman / RLS = optimal gain | Recursive Least Squares literature; NLMS stability | Basis for A3k gate; surprise ≠ optimal write signal |
| WM gating: input + output + release | Braver & Cohen 2000; Frank et al. 2001; O'Reilly & Frank 2006 | Basis for explicit release head + separate read/write gates |
| RECOLLECT gated WM network | PLOS One 2025 | Learns to flush memory at end of trial; prevents interference |
| WM capacity limits | Cowan 2001; Oberauer & Kliegl | Explains tag collapse from P=3; slot vs resource competition |
| Working memory as selection | Oberauer 2009; Journal of Cognition | Selection is the core WM function — matches Nagare's bottleneck |
