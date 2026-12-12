# Nagare core: consolidated design and development report

**Date:** 2026-12-11. **Status:** development, seeds 100–102. Nothing here is evidence (theory §8.2). The confirmation protocol in §8 is a draft until the user approves and freezes it.
**Code:** `nagare/rdm/core.py` (model, arm `N5k`), `rdm/protocol.py` and `experiments/unified.py` (joint task), `bench/run.py` (industry benchmarks), `experiments/suite.py`, `compose.py`, `transplant_mid.py`, `interference.py`, `release_probe.py`. Raw rows in `nagare/results/*.jsonl`. Theory: `Nagare-RDM-Theory.md` §4.0 (law, derivations D1–D5, factorial table).

## 1. Summary

The reference arm is now **N5k at N = 128**: the N1s core (delta plasticity on a sparse graph, a now-key with a learned sample-and-hold gate, symbol recommit) with **two changes: the fast synapses are keyed by the input token instead of by the recurrent state, and the ordinary write rate and retention are gated by the input (`dyn`, arm N4)**. **Correction (2026-12-11, from an external source audit):** the arm registered as N5k also enables input-gated plasticity (`dyn=True`), so it is N4 + input key, not the input key alone. The claim that the input key alone caused the gains is withdrawn until the true key-only arm N1k (`key="input"`, no `dyn`) is measured (running). N4 alone (dyn without the key) stays at chance on S3 and MQAR, so dyn by itself does not produce them; whether the key needs dyn is open.

**Key-only arm N1k [DEV, seeds 100–102] settles the attribution.** The input key alone gives S3 1.00 at length 1,024 on all three seeds, MQAR kv 8 token accuracy 0.97–0.98 (sequences 0.82–0.87; N5k 0.999 / 0.99), and on the joint task selection 1.00, reselection 0.97–1.00 / 0.00–0.01 and held-out composition 0.81–0.95 (transplant 0.81–0.94; N5k 0.96–1.00). Input-gated plasticity alone (N4) does nothing on S3 or MQAR. So **the input key causes the state tracking and most of the recall and composition gain; input-gated plasticity adds recall precision and about 0.08 held-out composition on top of the key.** N5k (both) stays the reference. Harder MQAR (32 pairs, length 256, vocabulary 1,024, seed 100): Transformer 1.00, 2-layer Gated DeltaNet 0.002 (fails at this budget); N5k 0.90 token accuracy (whole sequences 0.02), N1k 0.11. So at 32 pairs the Transformer leads, N5k is second and well ahead of Gated DeltaNet and the key-only arm; input-gated plasticity matters most for capacity. Nagare does not win this setting yet. The table below summarizes the earlier, easier development settings; it does not include the hard MQAR capacity gap. Baseline supervision and recommit differ as described below:

| Test | N5k (seeds 100–102) | GRU 64 | LSTM 64 | Gated DeltaNet | Transformer (2 layers) |
|---|---|---|---|---|---|
| S3 word problem, train 64, test 256 / 1,024 | **1.00 / 1.00** | 1.00 / 1.00 | 1.00 / 1.00 | 0.18 (2 layers) | 0.18 |
| MQAR, kv 8, vocabulary 256 | **0.99–1.00** | 0.08 | – | 1.00 (2 layers); 0.01 (1 layer) | 1.00 |
| Joint task selection P2 / P4 (D16) | **1.00 / 1.00** | – | – | 1.00 / 1.00 (1 layer, matched state) | – |
| Reselection correct / stale | **1.00 / 0.00** | – | – | 1.00 / 0.00 | – |
| Held-out composition (two operators) | **0.96–1.00** | – | – | 0.23–0.47 | – |
| A5 / S5 word problems | chance | chance | chance | chance | chance |

Baselines on S3 and MQAR are seed 100; Nagare rows are three seeds. A5 and S5 are not learnable by any model at this budget and do not separate models.

Per seed on the joint task (`singleT`), one checkpoint, all gates:

| Seed | Selection P2 / P4 (D16) | D0 / D64 (P2) | Reselection correct / stale | Presence | Composition in / held | Transplant (held) | Gates G1–G4 |
|---|---|---|---|---|---|---|---|
| 100 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.00 | 1.00 | 1.00 / 1.00 | 1.00 | pass |
| 101 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.00 | 1.00 | 1.00 / 0.99 | 0.99 | pass |
| 102 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.00 | 1.00 | 1.00 / 0.96 | 0.97 | pass |

Gates: G1 selection P2 ≥ 0.85 and P4 ≥ 0.60; G2 presence ≥ 0.80; G3 reselection correct ≥ 0.80 and stale ≤ 0.10; G4 held-out composition ≥ 0.50 (`bindperm2g`). Previous reference N1s: held-out 0.58–0.81, S3 and MQAR at chance.

**What this is not.** Three things are supplied: the now-key association, a teacher for the gate during training (removed before evaluation), and a decoder clean-up (symbol recommit). Gated DeltaNet received neither the teacher nor recommit. Without the teacher, the input-keyed arm (N5) keeps selection 1.00 and reselection 1.00 / 0.00, but held-out composition falls to 0.41–0.68 (DeltaNet untaught: 0.23–0.47). The fair comparisons (DeltaNet + recommit + equivalent supervision; both untaught) are the next experiments. This is an engineered computational reference, not emergent organization (H4).

## 2. The transition law (N5k, exact)

**Where the reusable intermediate lives (N5k, transplant by carrier, held-out operator pairs, seeds 100 / 101 / 102):** full state donor-following 0.998 / 0.991 / 0.974; activity $z$ only 0.002 / 0.009 / 0.000 (the recipient keeps its own answer, 0.99–1.00); now-slot only 0.537 / 0.963 / 0.917. Resetting $z$ leaves accuracy at 0.93–0.98, resetting the full state drops it to 0.12–0.13. So the intermediate is carried by the fast synapses, not by the activity, and the slot alone is sufficient on two of three seeds. Transplant moves the whole synaptic state, so which associations carry it is not yet localized.


State per sequence: activity $z_t\in\mathbb R^N$, fast synapses $S_t$ on the edges of a fixed ring graph $A$ (in-degree 8), and the previous drive $d_{t-1}$. Drive $d_t=E[x_t]$ (0 on NULL), slow weights $W$, learned now-pattern $c$, slot $h_t=(S_t\odot A)\,c$.

$$g_t=\sigma\!\big(v^\top d_t+u^\top z_t+c_0\big),\qquad z_{t+1}=\tanh\!\big(a\odot z_t+(W\odot A)z_t+(S_t\odot A)\,d_t+d_t+\beta(1-g_t)h_t+b\big)$$
$$\varepsilon_t=d_t-(S_t\odot A)\,d_{t-1},\qquad S'_{i\cdot}=\lambda_iS_{t,i\cdot}+\eta\,\frac{\varepsilon_{t,i}\,d_{t-1,\mathcal N(i)}}{1+\lVert d_{t-1,\mathcal N(i)}\rVert^2}$$
$$r_{t+1}=E_{\text{val}}^\top\,\mathrm{softmax}(Uz_{t+1}),\qquad S_{t+1,i\cdot}=S'_{i\cdot}+g_t\rho\,\frac{\big(r_{t+1}-(S'\odot A)\,c\big)_i}{\max(\epsilon_c,\lVert c_i\rVert^2)}\,c_i$$

Readout $y=Uz_{T+1}$, $\epsilon_c=10^{-2}$. Differences from N1s: (i) the write rate and retention are input-gated, $\eta_t=\eta\,\sigma(w_e^\top d_t+u_e^\top z_t+b_e)$ and $\lambda_{t,i}=\sigma(\lambda_i+w_l^\top d_t+u_l^\top z_t)$ (not shown in the equations above); (ii) the fast store is read with the current token, $(S\odot A)d_t$, and written as a normalized delta rule on token transitions $d_{t-1}\to d_t$, while the slow weights $W$ stay on the recurrent state. So each fast row is an associative memory of what followed which token: the same key at storage and at query, which is what MQAR needs and what a group multiplication table needs. The now-key, its gate and recommit are unchanged and still carry the held item and the composition. The slot identity $h_i\leftarrow(1-\rho g)h_i+\rho g\,r_i$ above the floor is unit-tested.

**Training (`unified.py`, `singleT`).** Phase 1: 2,500 steps `distractPDmix` (P 2–4, D ∈ {0, 4, 16, 32}) with oracle fading. Phase 2: 6,000 steps, 50% `reselectDmix` and 50% `composemix`, lr 2e-3, teacher windows after each QUERY and after the first operator, faded to zero by 60%. The teacher never reaches evaluation (`test_no_oracle_at_evaluation`). Benchmarks (`bench/run.py`): AdamW, warmup and cosine; S3 with a length curriculum 2 → 64 over half of 6,000 steps; MQAR 3,000 steps at length 64. Every model sees identical generated data.

## 3. How the data rewrote the model

Each change was made because a measurement located a failure; each prediction and its result is in theory §4.0.

| Failure measured | Diagnosis | Change | Result [DEV] |
|---|---|---|---|
| D = 0 fails for every arm, including A2 | single training delay | mixed-delay training | D0 0.97–1.00 |
| held-out composition 0.41–0.47 (N1) | intermediate transplant: the intermediate code depends on which operator made it | symbol recommit (N1s) | specialized 0.96–0.98; joint N = 64 0.47–0.54 |
| joint held-out stuck near 0.5 | schedules trade composition against delayed holding; end-point gradient cosines ≥ 0; extra training adds nothing | capacity N = 128 | 0.58–0.81, all gates on 3 of 3 seeds |
| release residue 0.05–0.13 | soft gate under-opens and leaks (residue predicts stale on 2 of 3 seeds) | binary latch (N2) | **refuted**: stale unchanged, selection lost |
| gate timing after op_a not learned | gate cannot see the cue | 2-step drive delay line (N1st, N2t) | **refuted**: held-out 0.21–0.41 |
| stale answers | ordinary writes move the slot | project ordinary writes off $c$ (N1p, N1sp) | **not supported**: stale 0.05–0.24 |
| normalisation near zero | $1/\lVert c_i\rVert^2$ unbounded | floor $\epsilon_c$ | never binds in trained models |
| S3 and MQAR at chance (N1s); DeltaNet perfect on selection without a teacher | state key differs between storage and query; ring graph mixes slowly; constant η and λ | input-gated η, λ (N4); random graph (N5r); **input-keyed fast synapses (N5k)**; all three (N5) | N4 small, N5r none; **N5k: S3 1.00 to length 1,024, MQAR 1.00, held-out 0.96–1.00** |
| state tracking needs a state × input table (derivation D5) | additive update cannot express a group table in one step | bilinear term + separate read gate (N6s, N6) | S3 1.00 to 512 as predicted; GRU/LSTM do **not** degrade at 1,024 (prediction refuted); A5 chance for all; N6 held-out 0.83–0.90 |

## 4. Diagnostics of the joint-training gap (N = 64; history)

| Test | Result |
|---|---|
| composition alone (`compose.py`, N1s) | held-out 0.96–0.98 |
| joint, 6,000 / 10,000 phase-2 steps | held-out 0.47–0.54 / 0.31–0.51 |
| trajectory, held-out every 1,000 steps (measurement only) | held-out ≈ 0.4 × in-distribution from the first measurable point; no early peak |
| gradient cosine between task families (end point, per parameter group) | 0.00 to +0.24 |
| gate after op_a vs elsewhere | not higher on 2 of 3 seeds |
| joint from scratch | 1 of 3 seeds trains |
| composition first, then reselection + composition | held-out 0.89–0.92; selection D16 0.54–0.79; reselection 0.43–0.56 |
| composition first, then distraction, then joint | held-out 0.35–0.68; reselection 0.77–0.91 |

Reading: the capabilities compete for what 64 units can represent at once, and whichever is trained last is kept. At 128 units the competition disappears on the main schedule. The composition-first schedule at 128 units passes on 2 of 3 seeds (seed 102 reselection 0.76 / 0.11).

## 5. Implementation and cost

- **Parity:** forward outputs and gradients match `medium.py` (5 arm pairs); trained-checkpoint outputs within 7e-6.
- **Cost per step (analytic, `flops_per_step`):** N1 11,268 at N = 64; N1s adds the recommit readout and embedding product. N = 128 doubles state and roughly doubles FLOPs; any baseline must get the same budget.
- **Capacity/mathematics update (2026-12-11):** [completed raw-row table](Nagare-Capacity-Results.md), derivations D5???D13 in the [living theory](Nagare-RDM-Theory.md). N5k degree 32 reaches 99.969% token / 99.023% sequence on hard MQAR, seed 100, versus Transformer 99.982% / 99.414%; degree 16 gives 99.44% / 83.01%. The low-degree 256??4 shape finishes at 45.11% / 0%; total synapse count alone is insufficient. Degrees 16/32 are being replicated on seeds 101???102. Separately, consistent confidence-weighted RLS (N8w) reaches 100% token/sequence in the 600-step acquisition screen on all three development seeds, versus original N8 95.12???96.53% / 69.73???77.54%. Confidence-only ablation carries the gain, and a fixed-weight inference intervention improves the old N8 checkpoint to 99.585% / 97.656% without retraining. Equal-total-state degree-72 NLMS also reaches 100% on seed 100: a covariance state-efficiency advantage is not established. Full-budget N8w versus degree-72 NLMS is running. The reference remains N5k; the new update stays experimental. Fifty repository tests pass, including actual write counterexamples, batch normal equations and factored-baseline gradient parity.
- **Speed attempt (chilicrisp, 2026-12-11):** brief "train at least twice as fast, identical losses"; per-sequence caching and whole-sequence drive gathers kept the losses identical but measured no reliable gain (CPU time per step 0.42 s baseline vs 0.44 s candidate, Â±30% run-to-run noise from co-running jobs); fusing the store reads into one matmul was slower. Verdict `over_budget`; not merged. The step is bound by the number of small ops per time step; a fused kernel is the remaining route.
- **Memory and speed (N = 64):** autograd 171.8 → 26.8 MiB per training step, 318 → 164 ms, versus the dense `medium.py`.
- **Tests:** 37 unit tests (`tests/test_core.py`), including the N4 and N6s start-as-N1s equivalences, the exact slot update, no oracle at evaluation, the write-protection identity and the reserved held-out split.

## 6. Defects found and fixed

- **2026-12-11, external source audit:** N5k mislabelled as key-only (it has `dyn=True`; true key-only arm N1k added); `state_reals()` omitted the previous drive of input-keyed arms (1,152 reported instead of 1,280 at N = 128; fixed, earlier benchmark rows carry the old value); `flops_per_step()` was not arm-specific (now counts the input key, dyn, recommit and bilinear terms); `suite.py confirm` ran a superseded schedule (now refuses); `unified.py` now refuses seeds ≥ 200 unless `NAGARE_HELD=conf`, a preregistration naming the code hash, and the frozen `singleT 2500 6000`, and records split and code hash in every row.

- **Unseeded initialization** in `suite.py` and `unified.py` before 2026-12-11: earlier per-seed numbers are single draws that cannot be reproduced exactly. Both now seed initial weights; repeat runs of one seed are identical (checked).
- `probes.intermediate_transplant` assumed a slot on arms without one; fixed.
- The old FLOP counter missed elementwise edge products; replaced by the analytic count.

## 7. What failed, kept

Binary latch N2 and N3 (joint: one seed collapses), gate delay lines N2t and N1st, write protection N1p and N1sp, joint-from-scratch, three composition-first curricula at N = 64, N1 with longer training, the DFO gates, population topologies, the surprise gate and the retrieval tag. Every row is in `results/*.jsonl`.

## 8. Confirmation protocol (draft, not frozen)

Frozen only on the user's approval; after freezing, no file in the code hash may change and the preregistration records the hash.

- **Arms:** N5k at N = 128 (treatment, `singleT`); N1k (key only) and N4 (dyn only) as the two single-change ablations; N1s at N = 128 (neither); N5k without the teacher (`noteach`); Gated DeltaNet with matched state, both untaught and with recommit plus equivalent supervision (to be built before freezing); GRU and LSTM on the benchmarks.
- **Fresh seeds:** 200–209 (10), initial weights seeded from the run seed.
- **Reserved split:** `NAGARE_HELD=conf`. Held-out operator pairs (1,0), (2,1), (3,2), (0,3), which development trained on and never measured as held-out. Development pairs are not used.
- **One checkpoint per seed** evaluated on every endpoint, n_eval = 2,000 per measure.
- **Primary endpoints** (one-sided, Holm across four; to be fixed at freeze): (E1) held-out composition on the reserved split, N5k lower 95% bound ≥ 0.50; (E2) held-out composition N5k − Gated DeltaNet (best fair variant) > 0.15; (E3) MQAR kv 8 and S3 at length 1,024: N5k non-inferior to the best baseline within 0.02; (E4) reselection correct − stale at P2 ≥ 0.80. Transplant donor-following on held-out pairs as a co-primary causal check.
- **Gate pass rate** (descriptive): number of seeds passing all of G1–G4.
- **Secondary, uncorrected:** D0 and D64, presence, stale ≤ 0.10, transplant donor-following, N1s vs GRU.
- **Power:** development held-out composition for N5k is 0.96–1.00 (SD ≈ 0.02), so ten seeds give a tight bound for E1; E2 depends on the fair DeltaNet variant, still unmeasured. The untaught spread (0.41–0.68) is wide; if the confirmation includes the untaught arm, fourteen seeds.
- **Exclusions:** none; a crashed run is rerun once with the same seed and reported.

## 9. Generated tables (history: N1 at N = 64, before 2026-12-11)

### Suite (dev), per seed

| arm | seed | sel P=2/3/4/6/8 (ph1) | resel P=2 c/s ph1 | resel P=2/3/4 c/s ph2 | presence new / old-stale ph2 | comp in / held | gates G1–G4 |
|---|---|---|---|---|---|---|---|
| N0 | 100 | 0.62/0.40/0.29/0.19/0.12 | 0.41/0.59 | 0.44/0.56 0.33/0.36 0.24/0.28 | — / — | 0.66 / 0.28 | ✗✗✗✗ |
| N0 | 101 | 0.62/0.40/0.32/0.19/0.14 | 0.38/0.62 | 0.41/0.59 0.34/0.38 0.25/0.30 | — / — | 0.64 / 0.27 | ✗✗✗✗ |
| N0 | 102 | 0.61/0.41/0.30/0.20/0.15 | 0.43/0.57 | 0.48/0.52 0.34/0.37 0.27/0.28 | — / — | 0.61 / 0.27 | ✗✗✗✗ |
| N1 | 100 | 0.94/0.86/0.77/0.53/0.40 | 0.16/0.76 | 0.82/0.10 0.69/0.12 0.58/0.14 | 0.94 / 0.93 | 0.83 / 0.30 | ✓✓✗✗ |
| N1 | 101 | 0.99/0.92/0.83/0.60/0.41 | 0.07/0.91 | 0.91/0.05 0.83/0.07 0.75/0.08 | 0.99 / 0.96 | 0.90 / 0.33 | ✓✓✓✗ |
| N1 | 102 | 0.95/0.85/0.71/0.52/0.38 | 0.16/0.80 | 0.79/0.13 0.73/0.16 0.63/0.18 | 0.94 / 0.91 | 0.92 / 0.34 | ✓✓✗✗ |
| N1u | 100 | 0.88/0.72/0.56/0.31/0.21 | 0.18/0.81 | 0.81/0.19 0.63/0.20 0.47/0.21 | 0.84 / 0.53 | 0.67 / 0.29 | ✗✓✗✗ |
| N1u | 101 | 0.96/0.85/0.71/0.44/0.27 | 0.12/0.87 | 0.87/0.12 0.73/0.15 0.59/0.15 | 0.90 / 0.71 | 0.64 / 0.32 | ✓✓✗✗ |
| N1u | 102 | 0.99/0.92/0.81/0.56/0.36 | 0.06/0.92 | 0.72/0.24 0.65/0.22 0.51/0.23 | 0.86 / 0.73 | 0.70 / 0.31 | ✓✓✗✗ |

| arm | effective params | state floats/seq | FLOPs/step (**invalid**: old counter, matrix products only; use `flops_per_step`) | ms/step (B=64) |
|---|---|---|---|---|
| N0 | 2633 | 576 | 43 | 0.94 |
| N1u | 2828 | 576 | 43 | 1.24 |
| N1 | 2829 | 576 | 43 | 1.23 |

### Training schedule controls (medium.py arms; phase 1 = 2,500 distractPmix steps, phase 2 = 2,000 reselectmix)

| arm | schedule | seed | phase | sel P=2/3/4/6/8 | resel P=2 c/s | resel P=3 c/s | presence new / old-stale |
|---|---|---|---|---|---|---|---|
| A2 | plain | 100 | 1 | 0.65/0.43/0.31/0.20/0.12 | 0.37/0.63 | 0.29/0.44 | — / — |
| A2 | plain | 100 | 2 | 0.62/0.39/0.30/0.18/0.13 | 0.43/0.57 | 0.31/0.38 | — / — |
| A2 | plain | 101 | 1 | 0.76/0.58/0.39/0.23/0.15 | 0.33/0.65 | 0.27/0.46 | — / — |
| A2 | plain | 101 | 2 | 0.76/0.58/0.41/0.26/0.17 | 0.73/0.27 | 0.48/0.25 | — / — |
| A2 | plain | 102 | 1 | 0.83/0.63/0.44/0.27/0.16 | 0.23/0.77 | 0.21/0.56 | — / — |
| A2 | plain | 102 | 2 | 0.78/0.54/0.41/0.25/0.17 | 0.52/0.48 | 0.37/0.38 | — / — |
| A2Gl | fade | 100 | 1 | 0.80/0.65/0.46/—/— | 0.32/0.62 | 0.25/0.52 | 0.51 / 0.75 |
| A2Gl | fade | 100 | 2 | 0.84/0.69/0.51/—/— | 0.80/0.20 | 0.60/0.20 | 0.81 / 0.55 |
| A2Gl | fade | 101 | 1 | 0.99/0.94/0.82/—/— | 0.10/0.84 | 0.14/0.74 | 0.88 / 0.98 |
| A2Gl | fade | 101 | 2 | 1.00/0.98/0.89/—/— | 0.86/0.07 | 0.77/0.10 | 0.98 / 0.98 |
| A2Gl | fade | 102 | 1 | 0.98/0.92/0.82/—/— | 0.14/0.78 | 0.15/0.70 | 0.62 / 0.94 |
| A2Gl | fade | 102 | 2 | 0.98/0.93/0.84/—/— | 0.86/0.05 | 0.78/0.07 | 0.97 / 0.63 |
| A2Nrl | fade | 100 | 1 | 0.98/0.87/0.70/—/— | 0.13/0.79 | 0.17/0.64 | 0.74 / 0.89 |
| A2Nrl | fade | 100 | 2 | 0.98/0.90/0.77/—/— | 0.90/0.06 | 0.74/0.09 | 0.96 / 0.75 |
| A2Nrl | fade | 101 | 1 | 0.99/0.95/0.85/—/— | 0.05/0.94 | 0.06/0.85 | 0.58 / 0.96 |
| A2Nrl | fade | 101 | 2 | 0.99/0.93/0.84/—/— | 0.82/0.14 | 0.73/0.16 | 0.92 / 0.76 |
| A2Nrl | fade | 102 | 1 | 0.93/0.77/0.60/—/— | 0.27/0.68 | 0.27/0.53 | 0.49 / 0.78 |
| A2Nrl | fade | 102 | 2 | 0.93/0.81/0.63/—/— | 0.84/0.15 | 0.67/0.17 | 0.88 / 0.41 |
| A2Nrl | nofade | 100 | 1 | 0.93/0.77/0.61/0.39/0.25 | 0.19/0.78 | 0.19/0.60 | 0.59 / 0.88 |
| A2Nrl | nofade | 100 | 2 | 0.92/0.79/0.66/0.42/0.26 | 0.75/0.25 | 0.54/0.22 | 0.86 / 0.55 |
| A2Nrl | nofade | 101 | 1 | 0.81/0.59/0.43/0.24/0.19 | 0.22/0.78 | 0.25/0.53 | 0.34 / 0.78 |
| A2Nrl | nofade | 101 | 2 | 0.75/0.54/0.38/0.25/0.16 | 0.37/0.63 | 0.31/0.46 | 0.45 / 0.67 |
| A2Nrl | nofade | 102 | 1 | 0.79/0.59/0.43/0.24/0.17 | 0.32/0.67 | 0.28/0.52 | 0.63 / 0.74 |
| A2Nrl | nofade | 102 | 2 | 0.82/0.61/0.46/0.25/0.18 | 0.75/0.24 | 0.53/0.22 | 0.78 / 0.57 |

### Capacity × delay (selection, phase-2 checkpoints; trained P ≤ 4, D = 16)

| arm | schedule | seed | parity max abs dy | D=0 P=2/3/4/6/8 | D=16 | D=64 | resel P=2 c/s D=16 | D=64 |
|---|---|---|---|---|---|---|---|---|
| N1 | fade | 100 | 6.1e-06 | 0.55 / 0.41 / 0.30 / 0.20 / 0.13 | 0.84 / 0.69 / 0.51 / 0.30 / 0.21 | 0.73 / 0.57 / 0.40 / 0.24 / 0.19 | 0.80/0.20 | 0.54/0.38 |
| N1 | fade | 101 | 3.3e-06 | 0.96 / 0.87 / 0.75 / 0.52 / 0.35 | 1.00 / 0.98 / 0.89 / 0.70 / 0.52 | 0.98 / 0.96 / 0.87 / 0.62 / 0.46 | 0.86/0.07 | 0.70/0.08 |
| N1 | fade | 102 | 5.6e-06 | 0.69 / 0.49 / 0.38 / 0.28 / 0.22 | 0.98 / 0.93 / 0.84 / 0.65 / 0.49 | 0.97 / 0.89 / 0.78 / 0.60 / 0.48 | 0.86/0.05 | 0.76/0.08 |
| N1u | fade | 100 | 6.9e-06 | 0.58 / 0.42 / 0.30 / 0.19 / 0.14 | 0.98 / 0.90 / 0.77 / 0.56 / 0.35 | 0.95 / 0.84 / 0.68 / 0.46 / 0.29 | 0.90/0.06 | 0.37/0.46 |
| N1u | fade | 101 | 6.0e-06 | 0.59 / 0.41 / 0.29 / 0.22 / 0.18 | 0.99 / 0.93 / 0.84 / 0.64 / 0.46 | 0.77 / 0.64 / 0.49 / 0.30 / 0.25 | 0.82/0.14 | 0.25/0.50 |
| N1u | fade | 102 | 4.8e-06 | 0.58 / 0.41 / 0.27 / 0.21 / 0.14 | 0.93 / 0.81 / 0.63 / 0.39 / 0.27 | 0.80 / 0.65 / 0.50 / 0.31 / 0.22 | 0.84/0.15 | 0.46/0.42 |
| N1u | nofade | 100 | 4.8e-06 | 0.53 / 0.35 / 0.28 / 0.18 / 0.14 | 0.92 / 0.79 / 0.66 / 0.42 / 0.26 | 0.87 / 0.70 / 0.55 / 0.32 / 0.22 | 0.75/0.25 | 0.31/0.67 |
| N1u | nofade | 101 | 1.4e-06 | 0.52 / 0.33 / 0.25 / 0.19 / 0.13 | 0.75 / 0.54 / 0.38 / 0.25 / 0.16 | 0.62 / 0.40 / 0.32 / 0.20 / 0.14 | 0.37/0.63 | 0.42/0.55 |
| N1u | nofade | 102 | 5.0e-06 | 0.55 / 0.36 / 0.25 / 0.19 / 0.15 | 0.82 / 0.61 / 0.46 / 0.25 / 0.18 | 0.49 / 0.37 / 0.26 / 0.18 / 0.14 | 0.75/0.24 | 0.47/0.47 |
| N0 | plain | 100 | 1.4e-06 | 0.52 / 0.32 / 0.23 / 0.15 / 0.14 | 0.62 / 0.39 / 0.30 / 0.18 / 0.13 | 0.61 / 0.43 / 0.28 / 0.17 / 0.13 | 0.43/0.57 | 0.43/0.57 |
| N0 | plain | 101 | 2.4e-06 | 0.51 / 0.34 / 0.29 / 0.17 / 0.13 | 0.76 / 0.58 / 0.41 / 0.26 / 0.17 | 0.74 / 0.54 / 0.38 / 0.25 / 0.15 | 0.73/0.27 | 0.59/0.39 |
| N0 | plain | 102 | 2.1e-06 | 0.48 / 0.34 / 0.24 / 0.16 / 0.12 | 0.78 / 0.54 / 0.41 / 0.25 / 0.17 | 0.73 / 0.55 / 0.42 / 0.24 / 0.17 | 0.52/0.48 | 0.49/0.51 |

- **medium A2Gl:** synapses 16384 B per sequence; autograd saved activations 171.8 MiB per training step (B = 64, T = 27)

- **core N1:** synapses 2048 B per sequence; autograd saved activations 26.8 MiB per training step (B = 64, T = 27)

### Composition with error classes (bindperm2g: 4 NULL between operators; bindpermg: operators adjacent)

| arm | teacher | seed | task | split | correct | stale intermediate | skipped first | wrong order | original | other |
|---|---|---|---|---|---|---|---|---|---|---|
| N0 | none | 100 | bindperm2g | in | 0.71 | 0.05 | 0.02 | 0.01 | 0.02 | 0.20 |
| N0 | none | 100 | bindperm2g | held | 0.33 | 0.12 | 0.08 | 0.06 | 0.04 | 0.38 |
| N0 | none | 100 | bindpermg | in | 0.29 | 0.10 | 0.04 | 0.05 | 0.04 | 0.48 |
| N0 | none | 100 | bindpermg | held | 0.25 | 0.10 | 0.05 | 0.12 | 0.05 | 0.43 |
| N0 | none | 101 | bindperm2g | in | 0.68 | 0.04 | 0.02 | 0.02 | 0.02 | 0.22 |
| N0 | none | 101 | bindperm2g | held | 0.36 | 0.15 | 0.04 | 0.07 | 0.01 | 0.37 |
| N0 | none | 101 | bindpermg | in | 0.39 | 0.06 | 0.04 | 0.04 | 0.02 | 0.44 |
| N0 | none | 101 | bindpermg | held | 0.33 | 0.09 | 0.05 | 0.11 | 0.02 | 0.41 |
| N0 | none | 102 | bindperm2g | in | 0.57 | 0.06 | 0.03 | 0.03 | 0.02 | 0.30 |
| N0 | none | 102 | bindperm2g | held | 0.32 | 0.12 | 0.09 | 0.04 | 0.03 | 0.39 |
| N0 | none | 102 | bindpermg | in | 0.29 | 0.12 | 0.08 | 0.05 | 0.03 | 0.44 |
| N0 | none | 102 | bindpermg | held | 0.25 | 0.11 | 0.11 | 0.05 | 0.05 | 0.43 |
| N1 | q | 100 | bindperm2g | in | 0.99 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 |
| N1 | q | 100 | bindperm2g | held | 0.46 | 0.15 | 0.10 | 0.05 | 0.03 | 0.21 |
| N1 | q | 100 | bindpermg | in | 0.58 | 0.08 | 0.03 | 0.09 | 0.01 | 0.20 |
| N1 | q | 100 | bindpermg | held | 0.41 | 0.11 | 0.05 | 0.15 | 0.03 | 0.25 |
| N1 | q | 101 | bindperm2g | in | 0.98 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 |
| N1 | q | 101 | bindperm2g | held | 0.44 | 0.10 | 0.10 | 0.03 | 0.00 | 0.33 |
| N1 | q | 101 | bindpermg | in | 0.52 | 0.13 | 0.05 | 0.06 | 0.01 | 0.23 |
| N1 | q | 101 | bindpermg | held | 0.38 | 0.15 | 0.17 | 0.04 | 0.03 | 0.23 |
| N1 | q | 102 | bindperm2g | in | 0.99 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| N1 | q | 102 | bindperm2g | held | 0.41 | 0.20 | 0.03 | 0.04 | 0.05 | 0.28 |
| N1 | q | 102 | bindpermg | in | 0.54 | 0.18 | 0.06 | 0.05 | 0.01 | 0.16 |
| N1 | q | 102 | bindpermg | held | 0.29 | 0.22 | 0.08 | 0.13 | 0.00 | 0.28 |
| N1 | qa | 101 | bindperm2g | in | 0.97 | 0.00 | 0.01 | 0.00 | 0.00 | 0.02 |
| N1 | qa | 101 | bindperm2g | held | 0.41 | 0.15 | 0.03 | 0.04 | 0.04 | 0.34 |
| N1 | qa | 101 | bindpermg | in | 0.51 | 0.10 | 0.04 | 0.05 | 0.02 | 0.28 |
| N1 | qa | 101 | bindpermg | held | 0.29 | 0.13 | 0.08 | 0.14 | 0.02 | 0.34 |
| N1 | qa | 100 | bindperm2g | in | 0.92 | 0.01 | 0.00 | 0.00 | 0.00 | 0.06 |
| N1 | qa | 100 | bindperm2g | held | 0.44 | 0.16 | 0.07 | 0.10 | 0.01 | 0.21 |
| N1 | qa | 100 | bindpermg | in | 0.46 | 0.12 | 0.07 | 0.04 | 0.01 | 0.31 |
| N1 | qa | 100 | bindpermg | held | 0.32 | 0.15 | 0.11 | 0.18 | 0.01 | 0.23 |
| N1 | qa | 102 | bindperm2g | in | 0.95 | 0.01 | 0.00 | 0.00 | 0.00 | 0.03 |
| N1 | qa | 102 | bindperm2g | held | 0.50 | 0.09 | 0.03 | 0.07 | 0.01 | 0.30 |
| N1 | qa | 102 | bindpermg | in | 0.41 | 0.12 | 0.03 | 0.07 | 0.05 | 0.33 |
| N1 | qa | 102 | bindpermg | held | 0.27 | 0.14 | 0.10 | 0.07 | 0.03 | 0.38 |
| N1u | q | 101 | bindperm2g | in | 0.90 | 0.02 | 0.01 | 0.01 | 0.00 | 0.06 |
| N1u | q | 101 | bindperm2g | held | 0.43 | 0.09 | 0.06 | 0.07 | 0.04 | 0.31 |
| N1u | q | 101 | bindpermg | in | 0.43 | 0.15 | 0.05 | 0.05 | 0.03 | 0.28 |
| N1u | q | 101 | bindpermg | held | 0.31 | 0.10 | 0.10 | 0.16 | 0.01 | 0.32 |
| N1u | q | 100 | bindperm2g | in | 0.95 | 0.01 | 0.01 | 0.00 | 0.00 | 0.03 |
| N1u | q | 100 | bindperm2g | held | 0.43 | 0.11 | 0.08 | 0.10 | 0.02 | 0.27 |
| N1u | q | 100 | bindpermg | in | 0.44 | 0.12 | 0.05 | 0.07 | 0.02 | 0.29 |
| N1u | q | 100 | bindpermg | held | 0.32 | 0.09 | 0.11 | 0.13 | 0.04 | 0.31 |
| N1u | q | 102 | bindperm2g | in | 0.94 | 0.00 | 0.01 | 0.00 | 0.01 | 0.04 |
| N1u | q | 102 | bindperm2g | held | 0.49 | 0.06 | 0.11 | 0.03 | 0.01 | 0.30 |
| N1u | q | 102 | bindpermg | in | 0.48 | 0.08 | 0.05 | 0.04 | 0.04 | 0.32 |
| N1u | q | 102 | bindpermg | held | 0.22 | 0.11 | 0.11 | 0.12 | 0.09 | 0.35 |
| N1u | qa | 101 | bindperm2g | in | 0.91 | 0.01 | 0.00 | 0.01 | 0.00 | 0.06 |
| N1u | qa | 101 | bindperm2g | held | 0.44 | 0.10 | 0.12 | 0.11 | 0.01 | 0.21 |
| N1u | qa | 101 | bindpermg | in | 0.58 | 0.13 | 0.05 | 0.05 | 0.01 | 0.18 |
| N1u | qa | 101 | bindpermg | held | 0.36 | 0.19 | 0.14 | 0.12 | 0.00 | 0.18 |
| N1u | qa | 100 | bindperm2g | in | 0.90 | 0.02 | 0.01 | 0.01 | 0.00 | 0.06 |
| N1u | qa | 100 | bindperm2g | held | 0.45 | 0.12 | 0.07 | 0.07 | 0.03 | 0.26 |
| N1u | qa | 100 | bindpermg | in | 0.56 | 0.09 | 0.05 | 0.04 | 0.01 | 0.25 |
| N1u | qa | 100 | bindpermg | held | 0.35 | 0.10 | 0.13 | 0.19 | 0.02 | 0.21 |
| N1u | qa | 102 | bindperm2g | in | 0.88 | 0.02 | 0.01 | 0.02 | 0.02 | 0.05 |
| N1u | qa | 102 | bindperm2g | held | 0.42 | 0.14 | 0.12 | 0.08 | 0.00 | 0.25 |
| N1u | qa | 102 | bindpermg | in | 0.54 | 0.12 | 0.05 | 0.05 | 0.02 | 0.23 |
| N1u | qa | 102 | bindpermg | held | 0.30 | 0.16 | 0.12 | 0.11 | 0.01 | 0.29 |
