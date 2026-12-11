# Nagare Sprint 3: test-suite rebuild, smoke test and review of findings

Date: 2026-12-10. Scope: everything gathered through Sprints 1–3 on RDM-01, plus the rebuilt test suite and its first runs. Every number is [DEV]: development seeds 100–102, never evidence. Per-seed tables are in `Nagare-RDM-01-Development-Report.md` §9. The theory is in `Nagare-RDM-Theory.md`.

## 1. Bottom line (updated after Sprint 3b, §7)

- **The failure is selection, not storage.** Every error is a stored value of the wrong pair (out of store ≈ 0.00 at P = 2–8). With no key at use, A2 picks the queried pair at 0.59 / 0.39 / 0.30 / 0.18 / 0.13 for P = 2 / 3 / 4 / 6 / 8, near chance from P = 3. Storage, addressing (requery 1.00) and the operator all work.

- **The existing pointer is weak, latent and distributed.** It lives in $S$, survives 120 input-free steps, has no small subspace, and is hurt by content, not by elapsed time. The tag-margin model is falsified: accuracy collapses faster than a noisy competition predicts.

- **Relevance timing alone does nothing for writes into storage.** An oracle-timed tag write scores the same as the identical write at random times (0.77 vs 0.77).

- **A same-law fix works when told when to write.** The "now-key" stores the current item again under a learned key and reads it back every step. With oracle timing it reaches 0.86 / 0.67 / 0.51 at P = 2 / 3 / 4, and its pointer moves 0.75 of answers under swap. With random timing or a learned gate it falls back to A2. It perseverates instead of releasing.

- **Reselection and held-out composition fail for every arm** (chance; 0.32–0.37). There are no item basins: one contracting attractor, and a neutral ping recovers nothing.

- **Verdicts on the two new documents.** The HPT becomes Nagare's engineered reference: its slots and heads target exactly the failure measured here. The multiscale framework (MAPD) restates Nagare's state object: four of its definitions are adopted, and it does not justify reshaping the program (§8).

## 2. The rebuilt test suite

One entry point, `nagare/experiments/suite.py`, with three modes:

| Mode | Seeds | Budget | Purpose |
|---|---|---|---|
| `smoke` | 100 | 150 steps | every arm × every probe; asserts plumbing invariants; numbers are not results |
| `dev` | 100–102 | 1,500 steps | exploratory runs (theory §8.2) |
| `confirm` | 200–209 | 1,500 steps | refuses to run without a preregistration file that names the current code hash |

**Arms** (flags on one class in `rdm/medium.py`, theory §8.1):

| Arm | What it adds |
|---|---|
| A2 | delta write (primary reference) |
| A3s | smooth surprise gate |
| A3d | modulator also reads its own drive $d_i$ and activity: learned relevance, no labels |
| A3sF | A3s with the gate floored for 4 steps after retrieval (oracle) |
| A2T / A2Tanti | retrieval-tag write $\pm(z_{t+1}z_t^\top)\circ A$ in an oracle window |
| A2Tl | the same with a learned per-unit gate |
| A2-frozen | $W$, $\phi$ parameters and $\mu$ stay at random initialization (theory §4.6) |
| GDN | gated DeltaNet baseline |

**Probes** (`rdm/probes.py`): task accuracy; tag-margin curve (P = 2–8 at D = 16, against the theory §4.4 prediction); pointer swap (the post-retrieval increment $I$ swapped from an episode that queried the other key, plus $I$'s sparsity); basin test (input-free settling with $S$ frozen, spectral radius of $\partial\Phi/\partial z$, return after perturbation); compute (effective parameters, state reals, FLOPs per step, wall-clock per step).

**New tasks** (`rdm/tasks.py`): `distractP{P}_{D}` for the tag-margin curve, and `distractmix`, which trains over D ∈ {0, 1, 2, 4, 8, 16, 32, 64}.

### 2.1 Smoke test: PASS

All 9 arms trained, ran every applicable probe, and met the invariants:
- losses are finite and fall;
- no NaNs;
- A2-frozen's frozen parameters moved by exactly 0;
- every probe returned.

The 16 unit tests still pass. One bug was caught and fixed: the accuracy helper passed an intervention hook to GDN, which does not take one.

### 2.2 Probe validation on trained checkpoints

The rebuilt probes, run on the existing distract(16) checkpoints, reproduce the Sprint 3 numbers:

| | A2 | A3s |
|---|---|---|
| intact accuracy | 0.71–0.80 | 0.49–0.50 |
| answer follows the donor after an $I$ swap | **0.60–0.64** | 0.51–0.53 (no pointer) |
| $I$ removed: own / other pair | 0.31–0.42 / 0.32–0.43 | 0.46–0.49 / 0.46–0.51 |
| $I$ participation ratio (of 512 edges) | 57–92 | 91–108 |
| FLOPs per step / wall-clock (batch 64) | 24.6 k / 0.34–0.39 ms | 32.8 k / 0.43–0.47 ms |

One probe was invalid as first written. The basin test read a distract-trained decoder at the query step, where it scores chance. The probe now refuses to report when the readout is below 0.5, and the basin test runs on binding-trained media instead (§4.2).

## 3. What Sprints 1–3 established

### 3.1 Binding and capacity (Stage 01)

| Test | A0 | A1 | A2 | A3s | GDN | GRU | A0@576 |
|---|---|---|---|---|---|---|---|
| binding(8) pair-correct | ≈ 0 | 0.000 | 1.000 | 1.000 | 1.000 | 0.00–0.01 | ≈ 0 |
| train P = 2–4, test P = 8 | 0.01–0.03 | 0.22–0.25 | 0.92–0.94 | 0.85–0.91 | 0.47–0.98 | 0.06–0.07 | 0.01–0.03 |

The write rule does the work: A0 matched on state (A0@576) fails.

### 3.2 Holding retrieved content (Stage 02)

distract(16): A2 0.69–0.81, A3s 0.48–0.53, GDN 0.11 (untuned), GRU 0.10–0.13.

Causal facts:
- Freezing writes after retrieval costs A2 0.35, and costs A3s nothing.
- Resetting $z$ before the operator costs nothing, and swapping $z$ transfers nothing.
- Retention decay and think-step erasure are ruled out.
- Swapping $I$ transfers *which pair* is answered, not the value:
  - donor queried the other key → answers follow the donor at 0.60–0.64;
  - donor's queried value changed → answers follow the donor at 0.01;
  - donor has different pairs → the same as removing $I$.

Failed remedies, kept as declared arms: slow units (0.54), surprise latch (0.49–0.55), longer training (0.53).

### 3.3 What the tag is made of: still open

Projecting each post-retrieval write onto the two pairs' storage footprints shows no growth on the queried pair and no one-shot boost either:
- both pairs lose a little: cumulative −0.69 to −0.74 on the queried pair, −0.69 to −0.79 on the competitor;
- the competitor loses slightly more;
- most of $I$ lies outside both footprints.

The working hypothesis is a relative bias, possibly competitor suppression, but the footprint basis is too coarse to settle it.

### 3.4 Theory changes these forced

- **Holding is activated storage** (theory §4.4).
- **One write law, two gain purposes:** surprise for learning writes, relevance for holding writes (§4.3).
- **The hold–update bound was corrected** from 1,399 to 48 steps at D = 64.
- **Review proposals:**
  - adopted: the basin gate, A2-frozen, the confirmatory-vs-exploratory rule, compute reporting;
  - conditional only: harmonic/oscillatory $S$;
  - declined, with reasons: the workspace hub, the port-Hamiltonian rewrite, the self-model loss (§6).

## 4. New results from the rebuilt suite [DEV, exploratory]

### 4.1 Tag-margin curve: the tag does not generalize beyond training

The D = 16 checkpoints, trained on P = 2 only, were tested at P = 2–8:

| P | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| theory §4.4 prediction | 0.70 | 0.55 | 0.46 | 0.36 | 0.30 |
| A2 | 0.68–0.80 | 0.38–0.42 | 0.24–0.28 | 0.17 | 0.12–0.13 |
| A3s | 0.49–0.54 | 0.32–0.35 | 0.24–0.25 | 0.17 | 0.12–0.13 |
| 1/P (picks a stored pair at random) | 0.50 | 0.33 | 0.25 | 0.17 | 0.125 |

At P ≥ 4, A2 falls to exactly the 1/P level. It still answers with a *stored* value (0.17 at P = 6 is above the 1/8 chance level), but picks among the stored values at random. The tag is gone.

**This is not yet a test of the tag-margin model.** P > 2 is outside training, and the model assumes the readout is unchanged. Two readings remain:
1. the tag mechanism is specific to two competitors (a real limit, which would falsify the model's form);
2. the readout simply never learned to compete among more than two.

The test needs media trained over mixed P. That is the next confirmatory candidate.

### 4.2 Basin test: a contracting attractor, but not an item basin

A2 trained on binding(4), 1,500 steps, vs the same with linear $\phi$:

| | A2 (tanh) | A2, linear $\phi$ |
|---|---|---|
| bg4 accuracy | 1.000 | 1.000 |
| settles after 40 input-free steps (final step change) | yes (0.009–0.018) | **diverges** (234–2,237) |
| spectral radius of $\partial\Phi/\partial z$, mean | 0.90–0.93 | 1.17–1.22 |
| share of episodes contracting (ρ < 1) | 0.78–0.97 | 0.00 |
| settled state decodes the retrieved item | **0.11–0.39** (chance 0.125) | 0.12–0.30 |
| perturbations return to the settled decoding | 0.84–0.92 | not meaningful (diverged) |

The tanh medium has a contracting attractor and linear $\phi$ does not, so the nonlinearity matters. But the attractor does not hold the retrieved item. It forgets it within 40 input-free steps.

By the gate in theory §4.5, this is **no evidence of item basins**, so clean-up is not yet a property of the medium.

Caveat: these media were trained to answer one step after the query, never to hold through input-free steps. A fair basin test trains with a variable number of think steps before the readout. Until that runs, this is a negative from development, not a refutation.

## 5. What is next, in order

Superseded by §7.4.

## 6. Files

| Path | What |
|---|---|
| `nagare/experiments/suite.py` | suite runner: smoke / dev / confirm |
| `nagare/rdm/probes.py` | tag margin, pointer swap, basin, compute |
| `nagare/rdm/medium.py` | new arm flags: `mod_drive`, `tag`, `tag_gate`, `gate_floor`, `-frozen` |
| `nagare/rdm/tasks.py` | `distractP{P}_{D}`, `distractmix` |
| `nagare/experiments/probes/validate_probes.py`, `basin_s3.py`, `tag_decomp_s3.py` | the runs in §2.2, §4 and §3.3 |
| `nagare/results/suite_smoke.jsonl`, `suite_validate.jsonl`, `s3_basin.jsonl`, `s3_tag_decomp.jsonl` | raw rows |
| `nagare/experiments/sprint3b.py` | Sprint 3b runner (13 jobs, `--worker i/k`) |
| `nagare/results/s3b_*.jsonl`, `results/ckpt/s3b/` | Sprint 3b rows and checkpoints |

## 7. Sprint 3b: storage vs selection (2026-12-10) [DEV, exploratory]

Prompted by review 3, which asked to separate storage from selection, test the tag at every P, look at the full output distribution, separate memory from expression, test release and reselection, and run proper controls. Full tables: development report §9.8. Theory changes: theory §4.4–§4.6, §6, §7.

### 7.1 Four capabilities, measured separately

| Capability | A2 result |
|---|---|
| storage | out of store ≈ 0.00 at every P and D |
| addressing | requery 1.00 |
| selection | 0.59 / 0.39 / 0.30 / 0.18 / 0.13 at P = 2 / 3 / 4 / 6 / 8 |
| utilization | value-changed swap: donor-following 0.01 |

### 7.2 Controls that decided things

| Question | Arms | Answer |
|---|---|---|
| does relevance timing help writes into storage? | A2T vs A2Tshift (same write, random time) | no: 0.77 vs 0.77 |
| symmetric or directed tag? | A2T vs A2Tdir | symmetric (0.77 vs 0.63) |
| strengthening or suppression? | A2T vs A2Tanti vs A2Trand | no clear difference (0.77 / 0.71 / 0.70) |
| law or outer loop? | A2-frozen | binding is the law's (1.000); the pointer needs training (0.50) |
| time or content? | input-free vs distractor filler | content: 0.60 vs 0.54 at D = 64 |
| is the item held in activity? | basin, ping, requery | no: ping 0.13–0.17, requery 1.00 |
| is the GDN baseline fair? | lr × steps sweep, 1 and 2 layers | GDN fails distract(16) at 0.10–0.14 everywhere |

### 7.3 Hold by re-storing (the now-key)

Write $\Delta S=\eta_N g_t\,(z_{t+1}-(W+S)c)\,c^\top/(1+\lVert c\rVert^2)$ in the relevance window, and read $\beta(W+S)c$ every step. For an isolated write the result is independent of P, release is an overwrite, and it uses no new carrier.

| Arm | P = 2 | 3 | 4 | 6 | 8 | zero-shot stale (P = 2) |
|---|---|---|---|---|---|---|
| A2 | 0.59 | 0.39 | 0.30 | 0.18 | 0.13 | 0.52–0.61 |
| A2N (write only) | 0.69 | 0.49 | 0.36 | 0.22 | 0.15 | — |
| **A2Nr (write + read)** | **0.86** | **0.67** | **0.51** | 0.31 | 0.22 | **0.56–0.81** |
| A2Nrshift (random timing) | 0.57 | 0.38 | 0.29 | 0.18 | 0.12 | — |
| A2Nrl (learned gate) | 0.56 | 0.36 | 0.27 | 0.16 | 0.12 | — |

The first version wrote under $c$ and never read it. That was an implementation gap, caught and fixed this sprint. With the read, the gain is large and holds on every seed, but it depends on oracle timing. It also perseverates: the read pushes the old item into the drive, so the second write re-stores it [hypothesis].

### 7.4 Next, in order

1. Release in the now-key: switch the read off during the write window, or write the input-driven state. Success: stale ≤ 0.10 at P = 2.
2. HPT-K1 vs A2Nr, with oracle entry, on mixed-P distraction and reselection.
3. Learned relevance for the now-key: fade the oracle over training, and train longer.
4. Composition with the now-key (chain(4), held-out `bindperm`).
5. Preregister A2Nr vs A2 (P = 2–4) on 10 fresh seeds once item 1 is settled.

## 8. Verdict on the multiscale framework (MAPD)

`Multiscale Recurrent Neural Dynamics.md` is coherent and well sourced. **It is not a reason to reshape Nagare**, because its core object is Nagare's: $X=(z,S,W,m)$ with $C=A\odot(W+S)\odot G$ is RDM-01's state and effective connectivity. It is a frame: by its own §13, everything beyond the five equations is "a candidate functional property". What it contributes are four sharp definitions, now adopted:
- **latent accessibility** (the ping test): run, and A2 fails it;
- **closure**, $\Psi(\Phi(X,u))\approx f(\Psi(X),u)$: the test for higher-order variables (theory §10);
- **content-relative stability**: replaces "find a basin" (theory §4.5);
- **regulation without content**, $C_{rs}=g(m)\bar C_{rs}$: proposed arm A2-pop, a population that gates another's read. It is held until the now-key's release and relevance problems are settled, because adding populations first would not target the measured failure.

Declined: populations as the organizing unit now; the explicit noise term; the consolidated definition of cognition, which describes rather than predicts.

## 9. Sprint 4: release decomposed, gated slot, RDM-02 adopted [DEV]

**Bottom line.** The now-key's slot causally decides the answer, and the readout can use a new item. What fails is the switch. Gating the slot fixes the switch, but models trained on reselection learn a readout that ignores the slot. The next substrate is RDM-02, interacting adaptive populations (theory §9.1). This supersedes §8's "populations declined": the measured failure is now regulation of influence, which is what populations with regulated communication target.

**Causal interventions** (`nagare/experiments/nowcausal.py`, eval-only; distract-trained A2Nr, reselection P = 2–4 pooled, correct / stale):

| Intervention | Result | Reading |
|---|---|---|
| none | 0.23 / 0.55 | perseveration |
| write off | 0.21 / 0.58 | old item not re-stored |
| write target without this step's read | 0.25 / 0.52 | direct feedback small |
| read off / clear slot | 0.29 / 0.35, 0.32 / 0.36 | the old slot's read drives stale answers |
| transplant new slot | **0.49 / 0.29** | readout can use the new item |
| transplant old slot | 0.16 / 0.64 | slot decides the answer |

After the switch window the slot is 0.81–0.84 old and 0.30–0.34 new. Derived: holding needs the read's loop gain $\alpha\to1$, and switching needs $\eta'(1-\alpha)k\gtrsim1$. The read-strength sweep shows the trade-off: holding peaks at the trained $\beta$ (0.85), and reselection stays at 0.24–0.34. A normalization defect also caps the per-window replacement at about 40%.

**A2G, a gated sample-and-hold.** One gate closes the read and opens an exact per-row overwrite ($h\leftarrow(1-\rho g)h+\rho g\,v$). The slot now switches (0.58–0.84 new), but reselection stays at chance and transplant has no effect. Distract results vary by seed (0.91 / 0.57 / 0.58). The random-timing control is at chance. On bindperm the oracle window lands on the operator steps, so that arm is invalid there. The learned scalar gate (A2Gl) learns nothing.

**Curriculum** (distract checkpoint fine-tuned on reselection): A2Nr reaches up to 0.66 / 0.32 at P = 2, against chance from scratch; A2G 0.32–0.46 / 0.25–0.31. Part of the gap is credit assignment.

**RDM-02, as fixed in theory §9.1:**
- 4 × 16 units with 6 local and 2 cross-population edges, at the same 64-unit / 512-synapse budget.
- Local target "what my population did not predict".
- Prediction from ungated synapses, dynamics through gated ones.
- Block-level, content-free communication gain first.
- Recurrent regulation.
- Ladder M0–M5 plus a {topology × gain} 2×2, gated on **presence** (transplant), not decodability.
- Now-key arms are kept as diagnostic controls. HPT stays the engineered reference.
