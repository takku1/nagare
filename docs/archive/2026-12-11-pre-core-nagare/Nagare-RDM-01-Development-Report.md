# Nagare RDM-01: first development report

Date: 2026-12-10. Theory: `Nagare-RDM-Theory.md` (RDM v1). Code: `nagare/` (10 tests pass).

**Status of every number here: [DEV].** Development seeds 100–102 (probes: seed 100 only), not preregistered, so nothing here is evidence. Comparisons to the earlier UCA fabric use that program's development numbers and are optimistic for both sides. No matched external baseline (gated DeltaNet, GRU, engineered reference) has been run yet, so **claim H3 (architectural advantage) is untested**.

## 1. Summary

- **Binding works from local synaptic writes alone.** Pair-correct is 1.000 at 8 pairs on all three seeds, with no supplied bind operator. Activity alone stays at the key-blind floor (0.001–0.002).
- **Holding stored content works.** Recall at twice the trained delay (120 → 240) is 1.000 on every seed. With distractors placed before the query, the surprise-gated medium reaches 0.991.
- **Holding retrieved content fails.** With the same distractors placed after the query, the gated medium falls to 0.50. The retrieved value lives in fast activity and the distractors overwrite it. Three remedies failed.
- **Composition is open:** chain(4) scores 0.52–0.61.
- **The math changed in two places.** The write needed per-unit normalization to be stable, and the prediction error had to be redefined (§4).

## 2. Setup

| Item | Value |
|---|---|
| medium | N = 64 scalar units, ring graph of degree 8 (sparse, local), tanh |
| state | activity z (64), fast synapses S (512 live entries), modulators m (64) |
| parameters | 6,217 (A0–A2), 6,224 (A3) |
| readout | linear, from z at the final step only (after one input-free step) |
| training | Adam, lr 3e-3, batch 64, 1,500 steps, grad-clip 1.0 |
| evaluation | 1,000 fresh sequences; binding also scored as pair-correct on swap twins |
| tasks | as defined in theory §5 (binding(P), distract(D), recall, chain(k)) |

Arms (theory §8.1): **A0** activity only · **A1** Hebbian write · **A2** delta write · **A3s / A3h** delta write with a smooth or step surprise gate · **A3s_perturb** A3s with the rev17 input-perturbation error.

## 3. Main sweep (`nagare/results/dev1.jsonl`)

Per-seed values (seeds 100 / 101 / 102). Binding columns show pair-correct; all other columns show accuracy.

| Task | A0 | A1 | A2 | A3s | A3h | A3s_perturb | Earlier UCA fabric |
|---|---|---|---|---|---|---|---|
| binding(8) | 0.002 / 0.002 / 0.001 | 0.000 / 0.000 / 0.000 | **1.000 / 1.000 / 1.000** | **1.000 / 1.000 / 1.000** | — | — | ≈ 0.41 without a supplied bind |
| distract(16) | — | — | 0.813 / 0.693 / 0.721 | 0.515 / 0.519 / 0.508 | 0.698 / 0.589 / 0.763 | 0.790 / 0.611 / 0.672 | 0.50–0.57 |
| recall 120 → 240 | — | — | **1.000 / 1.000 / 1.000** | **1.000 / 1.000 / 1.000** | — | — | 0.00–0.76 |
| chain(4) | — | — | 0.526 / 0.520 / 0.602 | 0.524 / 0.528 / 0.605 | — | — | 0.99 with supplied rotation; 0.38–0.52 without |

Chance: binding pair-correct 0; distract and chain 1/8; recall 1/8.

### Ladder predictions (theory §8.1)

| Prediction | Result |
|---|---|
| A0 stays at the key-blind ceiling | **holds** (pair-correct ≤ 0.002) |
| A1 escapes it | **holds at P = 4** (0.964 at the default step size, 600 steps); fails at P = 8 |
| A2 beats A1 at P = 8 | **holds** (1.000 vs 0.000) |
| A3 beats A2 on distract(16) | **fails** (A3s 0.51 vs A2 0.74 mean); explained in §5 |
| A3 beats A2 on doubled delay | **no difference** (both 1.000) |

## 4. Math changes forced by implementation

- **Prediction error.** The rev17 error $z_{t+1}-\Phi(z_t,0)$ measures how much input moves activity. In a linear medium it equals $Bu_t$, which is nonzero even for perfectly predictable input. RDM-01 uses $\varepsilon_t=d_t-((W+S_t)\circ A)z_t$ instead: the drive the synapses failed to predict. The old form survives as arm A3s_perturb. On distract(16) it scores 0.61–0.79, within the range of the others.
- **Write stability.** On one unit, a raw delta write scales that unit's error by $1-\eta\lVert z_{\mathcal N(i)}\rVert^2$, so it is stable only for $\eta<2/\lVert z_{\mathcal N(i)}\rVert^2$. The first dense arm broke that bound, saturated, and gave zero gradients (caught by `test_all_arms_forward_and_grad`). RDM-01 now divides each unit's write by $1+\lVert z_{\mathcal N(i)}\rVert^2$ (NLMS), which is stable for any $0<\eta<2$ and still local. `test_normalized_write_stable_dense` checks it.
- **Retention.** Retention λ is learned per unit (initial value 0.999) and is separate from the write gate. `test_retention_independent_of_write` checks that a shut gate gives exactly $\lambda^t$ decay.

## 5. Probes: why A3 does not help on distractors

All probes are scripts in `nagare/experiments/probes/`, run on seed 100.

**Where the gate opens** (`gate_by_role.py`, A3s, 1,500 steps, distract(16) accuracy 0.528):

| Token role | mean write gate | mean ε² |
|---|---|---|
| key–value pairs | 0.512 | 0.147 |
| query + key | 0.759 | 0.658 |
| distractors (all) | 0.326 | 0.064 |
| distractor blanks / values | 0.286 / 0.367 | — |
| operator | 0.776 | 0.479 |

The gate is selective: it writes less on distractors than on content. So a broken gate does not explain the failure.

**Distractor order** (`distractor_order.py`, 1,000 steps, D = 16):

| Arm | distractors before query | distractors after query |
|---|---|---|
| A2 | 0.843 | 0.601 |
| A3s | **0.991** | 0.501 |

This is the decisive result. When distractors arrive while the content is only stored in S, the gate protects it and A3s beats A2. When they arrive after retrieval, the value must be held in fast activity, and both arms fail. **The medium holds what it writes; it cannot hold what it retrieves.** This is the same distractor failure the UCA fabric had, now localized to one mechanism.

**Remedies tried (all failed):**

| Remedy | Before | After | Note |
|---|---|---|---|
| slow units, all 64 (time constants 1–30 steps) | 0.269 (A2L) / 0.246 (A3sL) | 0.223 / 0.239 | breaks binding: bg4 pair-correct 0.07 |
| slow units, a quarter of them | 0.779 / 0.867 | 0.673 / 0.542 | binding cost grows with the slow fraction: 1.000 / 0.994 / 0.971 at 0 / 1/8 / 1/4 slow (`slow_fraction.py`) |
| local latch (integration rate set by the unit's own prediction and surprise) | 0.835 (A2X) / 0.944 (A3sX) | 0.594 / 0.491 | |
| longer training, 3,000 steps | — | A3s 0.532, A3sX 0.553 | |

Why slow units fail: a slow unit integrates every recent token, so when keys are used as presynaptic patterns they all share the same blur, and retrieval stops depending on the key. A fixed integrator also cannot load a value quickly and then shut out what follows. The `leak` and `latch` flags stay in the code as declared negative arms.

**Hebbian step size** (`hebb_step_size.py`, binding(4), 600 steps): pair-correct 0.964 at η 0.5 and λ 0.999; 0.260 at η 0.5 and λ 0.9; 0.030–0.050 at η 0.1 or 0.02. So the A1 result depends on the step size, and at its best A1 still fails at P = 8.

## 6. Figures

`nagare/results/figures/`:
- `rdm01_binding.mp4` / `.gif` (5 s): one binding(4) episode in a trained A3s medium. Shown: activity on the unit ring, fast synapses being written (chords and heat map), per-unit surprise and write gate, and the readout settling on the correct value (v0, 0.99).
- `rdm01_binding_final.png`: the last frame of that episode.
- `rdm01_ladder.png`: the §3 sweep, mean and seed range per arm.

## 7. Limitations

- Development seeds only; the probes use one seed. Stated ranges are seed ranges, not confidence intervals.
- No external baselines yet: gated DeltaNet, GRU and the engineered reference are all still to run. The A2 binding result is close to what a DeltaNet is known to do, so H3 is the claim most at risk.
- Learning rate and step count are not tuned per arm. A3's distractor deficit could partly be optimization; the 3,000-step probe argues against that, but on one seed.
- The readout sees z after one input-free step. The think-step count was not varied.
- Parameter matching is within 0.2% across A0–A3, but state size was not equalized (A0 has no S); theory §8.1 calls for an enlarged-N A0 arm, which has not been run.

## 8. Next

1. **Stage 02, retrieved-content holding.** Candidates, judged on the before/after pair:
   - (a) retrieval as a write: the medium writes its own retrieved activity into S, which needs a write signal for predicted-but-needed content (theory open question 2);
   - (b) attractor holding: autoassociative writes make the retrieved pattern a basin (theory §4.5);
   - (c) a relevance signal in the modulators, distinct from surprise.
2. **Baselines**: gated DeltaNet, GRU and an enlarged-N A0, all matched per theory §8.1, on binding(2/4/8) including P = 6/8 beyond training.
3. **Stage 01 preregistration** on fresh seeds once the baselines exist.

## 9. Sprint 1–2 results (2026-12-10)

Every number below is [DEV]: seeds 100–102 are development seeds, never evidence. Raw rows are in `nagare/results/sprint1.jsonl`, `sprint2_diag.jsonl` and `sprint2_probe.jsonl`.

### 9.1 Audit

- **Parameter counts were inflated.** The stored dense W is masked to the graph. RDM-01 therefore has 2,633 *effective* parameters (2,640 for A3), not 6,217. External baselines are matched to the effective count: GRU 2,600, gated DeltaNet 2,714.

- **Replay is deterministic.** Rerunning A2 on binding(8), seed 100, after all code changes reproduces the final loss to every printed digit.

- **New integrity tests pass (16 in total).** Swap twins differ only in two value positions. A key-blind rule scores below 0.3 pair-correct. Pairings are fresh in each episode. Train and eval streams are disjoint. The output equals the linear readout of final z.

### 9.2 Matched baselines

**Binding(8)**, pair-correct, seeds 100 / 101 / 102:

| Model | Effective params | State reals | Pair-correct |
|---|---|---|---|
| RDM-01 A2 | 2,633 | 576 | 1.000 / 1.000 / 1.000 |
| gated DeltaNet | 2,714 | 256 | **1.000 / 1.000 / 1.000** |
| GRU | 2,600 | 18 | 0.008 / 0.002 / 0.001 |
| A0@576 (state-matched, activity only) | 23,625 | 576 | ≈0 (token acc 0.125–0.130, chance level) |

**Capacity transfer (bgcap)**: train with 2–4 pairs, test with 6 and 8 pairs. Pair-correct at P=6 / P=8, by seed:

| Model | P=6 | P=8 |
|---|---|---|
| A0 (no write) | 0.17 / 0.18 / 0.17 | 0.01 / 0.03 / 0.01 |
| A1 (Hebb) | 0.90 / 0.90 / 0.87 | 0.22 / 0.25 / 0.23 |
| A2 (delta) | 1.00 / 1.00 / 0.99 | **0.94 / 0.92 / 0.93** |
| A3s (smooth gate) | 1.00 / 0.99 / 0.98 | 0.91 / 0.88 / 0.85 |
| GRU | 0.14 / 0.17 / 0.18 | 0.06 / 0.06 / 0.07 |
| gated DeltaNet | 0.99 / 0.77 / 0.99 | 0.96 / 0.47 / 0.98 |
| A0@576 | 0.18 / 0.18 / 0.18 | 0.03 / 0.01 / 0.02 |

**Reading.**

- **The write rule, not the extra state, does the work.** The state-matched A0 fails both tasks.

- **Gated DeltaNet matches RDM-01**, as expected: its write rule is in the same family. So binding is not evidence for H3 (architectural advantage).

- **On capacity transfer, the RDM delta arms are more consistent across seeds than gated DeltaNet.** GDN seed 101 collapses to 0.47 at P=8. One bad seed in three is a stability hint, not an advantage claim.

- **Hebb (A1) generalizes partially to 6 pairs and fails at 8.** This matches its interference prediction.

**Holding through distractors (distract(16))**, accuracy, seeds 100 / 101 / 102. Chance is 1/8.

| Model | Accuracy |
|---|---|
| RDM-01 A2 | 0.80 / 0.69 / 0.71 |
| RDM-01 A3s | 0.49 / 0.48 / 0.53 |
| A0@576 | 0.28 / 0.24 / 0.48 |
| gated DeltaNet | 0.11 / 0.11 / 0.11 |
| GRU | 0.10 / 0.12 / 0.13 |

**Caution:** gated DeltaNet sits exactly at chance on every seed, under the shared protocol (1,500 steps, lr 3e-3) with no tuning. That looks more like failure to train than a measured limit. No maintenance advantage over GDN is claimed until a small lr × steps sweep for GDN on distract(16) is run (added to §9.5, step 4).

### 9.3 Sprint 2: maintenance diagnostic

Setup: each arm's distract(16) checkpoint, 1,000 fresh episodes per cell. Each intervention is an oracle applied at a known time (retrieval is at step 6). Distractor count D ∈ {0, 1, 4, 8, 16, 32, 64}, mixed distractors unless noted. Values are means over seeds 100–102.

| Condition | A2, D=0 | A2, D=4 | A2, D=16 | A2, D=64 | A3s, D=0 | A3s, D=16 | A3s, D=64 |
|---|---|---|---|---|---|---|---|
| C0 intact | 0.47 | 0.72 | 0.73 | 0.69 | 0.50 | 0.50 | 0.49 |
| C2 writes off after retrieval | 0.46 | 0.41 | **0.38** | 0.38 | 0.49 | **0.49** | 0.49 |
| C3 writes + decay off after retrieval | 0.46 | 0.41 | 0.38 | 0.38 | 0.49 | 0.49 | 0.49 |
| C4 writes off on the think step only | 0.47 | 0.72 | 0.73 | 0.69 | 0.50 | 0.50 | 0.49 |
| C5 reset fast activity before the operator | 0.49 | 0.72 | 0.73 | 0.69 | 0.51 | 0.50 | 0.49 |
| C5b noise on fast activity before the operator | 0.43 | 0.65 | 0.68 | 0.63 | 0.49 | 0.50 | 0.50 |
| C6 reset synapses after retrieval | 0.14 | 0.28 | 0.30 | 0.28 | 0.12 | 0.16 | 0.16 |
| C7 re-query (untrained format) | n/a | 0.61 | 0.61 | 0.55 | n/a | 0.47 | 0.47 |

Per seed at D=16, C0 → C2: A2 goes 0.80→0.30, 0.69→0.37 and 0.71→0.46; A3s goes 0.49→0.48, 0.48→0.49 and 0.53→0.50. Distractor type at D=16 (blank / value): A2 0.78 / 0.69; A3s 0.51 / 0.50.

**Step-by-step linear probes (seed 100, D=16).** These decode the queried value from z and from S's live entries. Chance is about 0.1; about 0.5 means "one of the two stored values".

| Step | A2 z | A2 S | A2 write | A3s z | A3s S | A3s write |
|---|---|---|---|---|---|---|
| 5 (key) | 0.50 | 0.52 | 4.65 | 0.51 | 0.50 | 3.75 |
| 7 (just after retrieval) | **0.90** | **0.90** | 2.31 | 0.63 | 0.60 | 0.72 |
| 10 | 0.81 | 0.92 | 1.72 | 0.50 | 0.59 | 0.41 |
| 22 (late distractors) | 0.18 | **0.92** | 1.10 | 0.44 | 0.55 | 0.22 |
| same step, A2 with writes off (C2) | 0.59 | 0.62 | 0 | | | |

### 9.4 What Sprint 2 establishes

- **A2 holds through writes into S after retrieval** (§9.6 corrects *what* they hold: a pointer, not the value). In the probe trace, A2 retrieves the value into z (0.90) and writes it into S on the next steps (S decodability 0.62 → 0.90). S keeps it while z fades to 0.18. With writes off, S stays at 0.62, and accuracy falls by 0.35 on average.

- **A2 needs a few steps after retrieval.** It scores 0.47 with zero distractors, 0.57 with one and 0.72 with four or more. The checkpoints were trained only at D = 16, so D = 0 and 1 are out of distribution. The most likely reading is that the readout learned to use the value rewritten into S, which takes a few write steps. Training over mixed D would show whether this is a real limit or a training artifact.

- **Decay and think-step erasure are not the cause.** C3 equals C2, and C4 equals C0, at every D.

- **A3s's gate blocks the holding writes. Supported, and refined.** Freezing writes after retrieval changes nothing for A3s, at any D, on all three seeds. Its write magnitude after retrieval is about a third of A2's (0.72 vs 2.31). The refinement: A3s also never retrieves sharply (z peaks at 0.63, vs 0.90 for A2). Its failure starts at retrieval, and the closed gate then stops it from storing even the weak retrieval. Its ≈0.5 comes from S still holding both pairs (C6 drops it to 0.15) while the query identity is lost.

- **Value distractors hurt A2 more than blanks** (0.69 vs 0.78): interference from content-like input.

### 9.6 Sprint 3 first probes: what the post-retrieval writes hold (2026-12-10)

Oracle swaps at the operator on the distract(16) checkpoints, 1,000 episodes per cell, mean over seeds 100–102. Notation: $S_{op}=\Lambda^k S_{ret}+I$, where $I$ is the post-retrieval increment, obtained exactly as intact minus writes-off-after-retrieval. "Follow" is the fraction of answers equal to each candidate's correct answer. Scripts: `experiments/probes/mechanism_s3.py`, `pointer_s3.py`, `pointer_kind_s3.py`. Rows: `results/s3_mechanism.jsonl`, `s3_pointer.jsonl`, `s3_pointer_kind.jsonl`.

| Condition at the operator (A2) | follow own answer | follow donor's answer |
|---|---|---|
| own $I$ (identity; writes off at op/think) | 0.66 | n/a |
| no $I$ | 0.30–0.43 | (other pair: 0.32–0.43, a 50/50 split) |
| $I$ from donor: same pairs, queried value changed | 0.51–0.60 | **0.01** |
| $I$ from donor: same pairs, other key queried | 0.24–0.39 | **0.60–0.64** |
| $I$ from donor: different pairs, same queried position | 0.36–0.45 (≈ no $I$) | n/a |
| $z$ from donor (other key queried), $S$ intact | 0.72–0.81 | 0.18–0.28 |

A3s: every condition splits about 50/50 between the two stored pairs (0.46–0.53). No pointer exists anywhere.

**Sparsity of $I$.** It is zero off the graph. Within the 512 live edges, 23–35 edges carry 50% of its energy and 154–174 carry 90%; participation ratio 57–91 edges.

**What this establishes.**
- **The post-retrieval writes hold a pointer, not the value.** They bias the store toward the queried key→value association relative to the other one (a relative bias; see the decomposition). The operator then retrieves the strongest association without a key. This corrects §9.4 and the earlier theory text ("stores the retrieved value").
- **The pointer is association-specific.** It is not "first pair" or "second pair".
- **Fast activity carries no pointer at the operator.** Swapping $z$ leaves the answer with $S$.
- **A3s's 0.50 is exactly the no-pointer level** (1/P with P = 2).

**Tag decomposition** (`experiments/probes/tag_decomp_s3.py` → `results/s3_tag_decomp.jsonl`). Each post-retrieval write is projected onto the two pairs' storage footprints. A footprint is the decay-corrected change in S over the pair's key, value and one lag step.
- In A2 the cumulative projection is negative on both footprints: −0.69 to −0.74 on the queried pair, −0.69 to −0.79 on the competitor. The queried pair loses 0.00–0.10 less.
- Per-step projections shrink toward zero over the distractors.
- A3s shows the same pattern at about a third of the size.

So there is neither self-reinforcing growth nor a one-shot strengthening on the queried association. The weak differential suggests suppression of the competitor, but most of $I$ lies outside both footprints, so the mechanism is not settled. The §9.6 conclusion that $I$ carries which pair, from the swaps, is unaffected.

**Exploratory and negative.** A local relevance proxy (share of each unit's drive coming from S) does not peak at retrieval. In A2 it rises steadily over the distractors, from 1.2 to 4.9; in A3s it plateaus near 1.5. So it cannot mark when to tag. The A2 growth hints at a self-reinforcing tag, which is untested.

**Correction to `brain/UNDERLYING-ANALYSIS.md` §3.1, checked numerically.** For a scalar leaky memory with unit-variance distractors, holding a sign at 0.9 accuracy needs $\lambda^D \ge 1.28\sqrt{(1-\lambda)/(1+\lambda)}$. The minimum update time is then 17 / 48 / 147 / 472 steps for D = 16 / 64 / 256 / 1024, against the analysis's 1,399 at D = 64. The trade-off is real (about $D^{0.8}$) but much smaller than stated.

### 9.7 Rebuilt suite: smoke test and first gating probes (2026-12-10)

The full write-up is in `Nagare-Sprint3-Review.md`.
- The suite (`experiments/suite.py`) smoke-tests all 9 arms: PASS.
- The probes reproduce the §9.6 swap numbers.
- Tag margin, from P = 2-trained checkpoints: A2 falls to the 1/P level at P ≥ 4. This is outside training, so it is not yet a test.
- Basin: tanh A2 contracts (ρ 0.90–0.93) where linear φ diverges, but the attractor does not hold the item (0.11–0.39).

### 9.8 Sprint 3b: selection, release, composition and relevance controls (2026-12-10)

All [DEV], seeds 100–102, 1,500 steps, lr 3e-3 unless stated. Runner `experiments/sprint3b.py` (jobs: selection, holding, reselect, compose, frozen, relevance, nowbind, nowshift, nowreselect, nowread, basin, gdn, gdn2); rows in `results/s3b_<job>.jsonl`, checkpoints in `results/ckpt/s3b/`. New tasks in `rdm/tasks.py`: `distractPmix` (train P ∈ {2,3,4}, D = 16), `holdmix` (P 2–4, D ∈ {0…64}, blank / value / input-free filler via the NULL token), `reselectmix` (50% reselect), `bindperm` (two permutations, held-out pairs). New probes in `rdm/probes.py`: `outcomes`, `reselect_probe`, `pathway`, `latent`, full-dynamics `basin`.

**Selection (`distractPmix`, D = 16).** Out of store ≈ 0.00 at every P and D for A2 and A3s.

| Arm | P = 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| A2 | 0.59 | 0.39 | 0.30 | 0.18 | 0.13 |
| A3s | 0.50 | 0.33 | 0.25 | 0.17 | 0.13 |
| A2N (now-key write, no read) | 0.69 | 0.49 | 0.36 | 0.22 | 0.15 |
| A2Nshift | 0.53 | 0.34 | 0.24 | 0.17 | 0.13 |
| A2Nl | 0.61 | 0.40 | 0.31 | 0.19 | 0.13 |
| **A2Nr (write + read, oracle)** | **0.86** | **0.67** | **0.51** | 0.31 | 0.22 |
| A2Nrshift | 0.57 | 0.38 | 0.29 | 0.18 | 0.12 |
| A2Nrl | 0.56 | 0.36 | 0.27 | 0.16 | 0.12 |

A2Nr per seed at P = 2: 0.85, 0.86, 0.88. Tag-margin model refit at P = 2 (δ ≈ 0.32) predicts 0.59 / 0.43 / 0.34 / 0.24 / 0.19 for A2: observed falls faster. Pointer swap at P = 2 (follow donor when $I$ comes from the other-key episode): A2 about 0.12 above removed, A2Nr 0.75, A2N 0.64, controls ≈ 0.5. Pathway removal: no rank-P subspace beats matched random. Latent: operator accuracy flat over 0–40 input-free steps; zero-z no effect; S-pre-retrieval removes it; ridge probe from S 0.50–0.65, from z at chance.

**Holding (`holdmix`).** D = 16: input-free 0.58, distractors 0.60. D = 64: input-free 0.60, distractors 0.54. Flat to 120 input-free steps; requery after the hold 0.53.

**Reselection.** Trained on `reselectmix`: every arm at chance between current and stale (A2 P = 2: 0.49 / 0.51; A2Nr 0.48 / 0.52). Zero-shot on distract-trained checkpoints: A2 stale 0.52–0.61, A2Nr stale 0.56–0.81 (perseveration).

**Composition (`bindperm`).** In distribution / held-out: A2 and A3s 0.67–0.69 / 0.32–0.33; A2N 0.85 / 0.37; A2Nr 0.84 / 0.35; A2Nrl 0.72 / 0.35; A2Nshift 0.65 / 0.32.

**Relevance arms (distract(16), train accuracy, per seed).** A2T 0.79 / 0.85 / 0.69; A2Tshift 0.77 / 0.77 (2 seeds); A2Trand 0.82 / 0.79 / 0.51; A2Tanti 0.62 / 0.76 / 0.74; A2Tdir 0.73 / 0.61 / 0.56; A3sF 0.76 / 0.57 / 0.50; A3d 0.50 / 0.52 / 0.49.

**Frozen outer loop.** A2-frozen bg4 1.000; distract(16) ≈ 0.50 with no pointer.

**Basin (bg4-trained, full dynamics).** A2: ρ 0.87–0.94, step change 0.011–0.015, settled decode 0.14–0.27, settle-40 0.06–0.13, ping 0.13–0.17, requery 1.00. A2lin: ρ 1.16–1.22, diverges; requery 0.77–0.92.

**Gated DeltaNet on distract(16).** 1 layer, lr ∈ {1e-3, 3e-3, 1e-2} × steps ∈ {1,500, 6,000}: 0.10–0.14. 2 layers: 0.10–0.13. Binding (bg4) still 1.000, so this is the task's no-key operator step, not a broken harness [hypothesis; not separately verified].

**Code fix during the run.** `oracle_window` marked only the first QUERY, so the first A2N reselect run had no window at the second query. Fixed (window after every QUERY) and rerun (`nowreselect`); the result did not change.

### 9.5 Decision for Sprint 3 (revised after external review)

Sprint 2 justifies continuation work, but the review's main point is adopted: **A2 is the primary reference, not A3s's predecessor.** A2 already performs useful writes after retrieval under the plain law. The first job is to understand that behavior, then learn to regulate it without suppressing it. In order:

0. **Target the tag margin (from §9.6).** Holding works through a sparse association tag, so the lever is its margin, not a new buffer. Measure accuracy against the number of stored pairs P at fixed D, and test a direct retrieval-tag write (theory §12, candidate a′) against A2.
1. **Retrain A2 over mixed D (0–64).** The checkpoints saw only D = 16, so the low-D numbers above are out of distribution. Everything below runs on the mixed-D checkpoints.
2. **Time vs content.** At matched step counts (0–64): input-free steps, blank tokens, value tokens, each with writes on and writes off. This separates computation time, neutral drive and content interference. The blank-vs-value split at D = 16 (0.78 vs 0.69) is the only data so far.
3. **Counterfactual S swap: done (§9.6).** It showed a pointer, not content transfer.
4. **Gated DeltaNet: tune on distract(16) first** (lr × steps sweep; it is at chance untuned), **then run it under the same interventions.** If GDN holds the same way, this is a shared fast-weight property, not a Nagare one (H3).
5. **A3s gate-floor oracle**, then **retrieval-phase gate ablations** for A3s's weak retrieval (0.63 vs 0.90).
6. **A2 with minimal learned regulation**, chosen to keep the post-retrieval writes intact.
7. **Explicit continuation writing, then relevance modulation**, only if 1–6 leave a gap.

Every arm is preregistered and must match or beat A2 at D = 16. Probes are extended beyond seed 100. Failed arms stay in the record.
