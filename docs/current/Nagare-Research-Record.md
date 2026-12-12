# Nagare research record (mandate loop)

Working brief: `Nagare-Research-Mandate.md`. Reference architecture (N5k) stays frozen; candidates are separate until demonstrated. Development seeds 100–102; untouched-seed confirmation is a separate requirement.

## Iteration 1 (2026-12-12): does the write gate learn relevance or benchmark roles?

**Evidence pass.** Verified against raw artifacts (not summaries): degree knee (d8 2.3% → d16 83% → d32 99.0% seq, seed 100 cpu, cuda rows identical); 256×4 collapse (45.11%/0% at matched synapse count); ablation (write-only N5ke ≈ full N5k 89.8%, retention-only N5kl ≈ keyless N1k ≈ 11%); N8/N8s full-budget bench rows (49.04/0, 90.15/2.93); N8w full-budget cuda 79.83/0 vs d72 NLMS 100/100 at equal params — RLS state-efficiency refuted on seed 100; D14 certificate (0 errors, slot err < 6.5e-6, no-write collapse); group_from_table reproduced 6/6.

**New measurement (read-only probe, no training).** `diagnose.inspect` on the saved full-budget N5k d32 seed-100 checkpoint (`final.pt`, 64 episodes): mean write gates — start 0.57, key→value 0.71, value→key 0.019, query 0.003, filler transitions ≈0.001; probe accuracy 0.9995. This supersedes the screen-level note that N5k gates sit near one on all roles: at full budget the gate is sharply role-selective. The write-acceptance lever (ablation result) is therefore implemented as strong suppression of everything except key→value writes.

**Why this is Q1.** If the gate detects benchmark transition roles (study-phase k→v vs everything else), the headline capacity result rests on a benchmark-specific trick and transfer is unmeasured. If it detects reusable relevance (novelty / unpredictability of the write), the mechanism generalizes. No existing artifact distinguishes these: all gate probes use the same MQAR role structure as training.

**Competing hypotheses.**
- H-rel (relevance): gate ≈ f(novelty of transition); follows the information, not the role. Predicts: under role remapping (same statistics, different surface roles), acceptance follows the predictive relationship.
- H-role (role detector): gate ≈ f(token band / position in episode). Predicts: acceptance stays with surface roles after remapping; transfer task fails while same-structure retraining succeeds.
- H-mem (memorized pairs): gate is irrelevant; the store memorized training pairs. Already disfavored: held-out composition and 1024-length probes use unseen combinations. Kept as null.

**Predictions before testing.** Under H-rel, a role-remapped MQAR (e.g., value→key→query ordering with identical pair statistics) keeps token accuracy within 5 points with no retraining. Under H-role, accuracy collapses toward the no-write baseline and gates stay with the old roles.

**Falsification.** H-rel is rejected if acceptance stays with surface roles after remapping. H-role is rejected if acceptance follows the remapped predictive relationship. Either way the gate mechanism is localized by construction (per-row write gate), satisfying the causal-probe standard.

**Protocol (minimal, no training).** New eval-only MQAR variant with permuted study-phase roles, same P/vocab/length; run the frozen d32 checkpoint; record per-role gates + accuracy. Cost: minutes on CPU. Controls: original-role eval (already 0.9995), finite-state lookup on the same remapped labels (ceiling reference). If the checkpoint fails transfer, the follow-up is a small retraining test (does the gate re-learn to the new roles within the acquisition screen budget?) — that run needs approval as new compute.

**Correction 2026-12-12 (independent audit caught a labeling defect).** The remapped arm of `transfer_probe.py` mirrored the completing/opening codes with the token order. Completion is positional (second token of a pair), so the remapped labels were reversed; the 0.709 "completing" acceptance was actually pair-*opening*. Fixed in code with a pinned comment; `test_probe_labels.py` (4 fixtures: kv order, vk order, gaps, query/filler labeling) now guards every ordering. Original artifact preserved as `transfer_probe_d32_100.json` (v1, labels wrong, accuracy unaffected); corrected rerun saved as `transfer_probe_d32_100_v2.json`.

**Corrected result.** Remapped: completing 0.018, opening 0.709, accuracy 0.0005. The gate does not follow completion at all — it accepts the k→v surface transition in both orders (0.707 / 0.709) and rejects v→k (0.019 / 0.018), while the start gate reads the drive band (0.57 key-band vs 1.0 value-band). H-phase (pair-phase rule) is therefore dead: the supposedly phase-following acceptance was the mislabeled opening transition.

**Revised verdict.** H-role-surface is SUPPORTED (acceptance stays with the k→v surface transition; accuracy collapses as predicted). H-rel is rejected (accuracy 0.0005, no relevance transfer). The Q1-vs-iteration-2 "contradiction" dissolves: corrected Q1 matches bandswap almost exactly (0.018/0.709 vs 0.019/0.713), as expected — bandswap is just remap plus band exchange, and the band exchange changed nothing measurable.

**Iteration 2 (complete).** Separate phase from relational completion with aperiodic pairs (random 0–3 filler gaps; `flip` arm additionally randomizes within-pair order), and test the band component by swapping key/value vocab halves. Both eval-only on the same frozen checkpoint (`it2_probe.py`). Pre-registered predictions: (a) if the gate is phase-driven, aperiodic acceptance stays on odd-t positions and completing-gate falls off-position; if completion-driven, completing-gate stays ≈0.7 wherever pairs land. (b) If the start-gate asymmetry is a band effect, bandswap moves it (high on value-band starts becomes high on key-band starts); if positional, start stays ≈0.57. Retraining tests wait for those outcomes.

**Iteration 2 result (2026-12-12, `it2_probe.py`, 256 episodes/arm, `it2_probe_d32_100_v2.json` with distributions and per-token means; v1 preserved).**

| Arm | Accuracy | start | completing | opening | query |
|---|---|---|---|---|---|
| standard (control) | 1.0000 | 0.570 | 0.705 | 0.017 | 0.003 |
| aperiodic (gaps, k,v kept) | 1.0000 | 0.346 | 0.653 | 0.013 | 0.003 |
| aperiodic+flip (order random) | 0.5015 | 0.654 | 0.366 | 0.357 | 0.004 |
| bandswap (bands exchanged) | 0.0000 | 0.998 | 0.019 | 0.713 | 0.503 |

**Confound audit (all reviewer items addressed).** (1) `it2_probe` labels assign roles at generation time and are unaffected by the Q1 defect — verified by the new fixtures. (2) Aggregation: v2 rerun (256 episodes) records full distributions and per-token means. The flip arm is CONFIRMED selective, not uniform: completing-gate distribution is bimodal (48% firmly closed <0.1, 7% open >0.9, median 0.51) — the reviewer's half/half reading. (3) No identity effect: per-token gate means within the accepted population are tight (all 512 value tokens 0.57–0.86, std 0.047; bandswap's 511 accepted tokens likewise) — a population-band rule, no per-token identity needed. H-id as an individual-identity account is rejected. (4) Aperiodic query placement changes are documented; accuracy is unaffected (1.0 both). (5) Bandswap band asymmetry is one token (511 vs 512 accepted tokens, from the randint bounds) — negligible, documented in code. (6) The aperiodic-start difference (0.35 vs 0.58) resolved on inspection: start counts aggregate across positions and filler-history in z suppresses the gate — a context effect, consistent with the rule below, and immaterial to queried accuracy.

**Surviving rule (simplest sufficient account).** Accept iff the drive token is in the trained value population (upper vocab half), conditioned on recurrent context (previous-token band, filler history, query state). Check the matrix: standard k→v accept / v→k reject; remapped identical (bands unchanged); aperiodic same off-position; flip bimodal by transition direction; bandswap accepts upper-band drives (keys there now: opening 0.713, queries 0.503) and rejects lower-band drives (values there now: 0.019). Start gate reads drive band (0.57/1.0). No phase, novelty, confirmation, or identity term is needed. The query-write 0.503 in bandswap is predicted by the same rule (query drives are upper-band there), not a separate anomaly.

**Causal clamp (eval-only intervention, `transfer_probe --clamp`).** Force-writing with a saturating bias (+25 vs measured gate-dot range 9.3) on remapped completing moves: accuracy 0.0044; forcing all study writes: 0.0034. Gate rejection is therefore NOT the sole blocker — the downstream store/retrieval path is direction-locked independently (reversed v→k writes cannot serve forward key queries). Acceptance and storage-direction are now separated: fixing the gate alone would not restore transfer.

**Iteration 3 (revised; gate-only retraining DEPRIORITIZED).** Interpretive matrix for the proposed retrain: success would show the gate *can* re-adapt, not that embeddings are innocent (frozen readout and direction-locked storage stay as confounds); failure would be ambiguous across optimization, frozen readout, and storage direction. The clamp result already answers the cheaper question (gate is not the sole cause), so retraining now buys little. Next highest-value step under the mandate: P15/L2 stripping (offline spectral work, CPU-only) or the k/P pair-count sweep design — no new full-budget training proposed at this time.

**Next after Q1.** P15/L2 stripping (remove axiom checks / 4-D selection from table recovery one at a time); k/P pair-count sweep design. Queued, not started.

## Iteration 3 (2026-12-12): L2 prior-stripping cut 1 + runtime profile + competitive prereqs

**Candidate pricing (from repo state, before spending).** k/P sweep needs new full-budget training (no P≠32 hard-MQAR rows exist; GPU campaign controller was stopped; ~13 GPU-min/run) — deferred, design recorded below. Gate-only retrain stays deprioritized (clamp answered the cheaper question). L2 tabulation and runtime profiling cost CPU minutes with no training — executed.

**1. Discovered (L2, `l2_robustness.py`, `l2_robustness.json`).** Cluster dimensions mirror the irrep decomposition exactly (A5: 1,3×6,4×4,5×5; S5: 1×2,4×8,5×10,6×6), and a faithful 4-D cluster is found for 20/20 commutant seeds on all six tables — recovery is robust, not lucky. But faithful clusters exist in dims [3,4,5] (A5) and [4,5,6] (S5): faithfulness+closure alone do NOT select the compiled 4-D rep, and smallest-faithful would pick the 3-D irrep for A5. So the dim==4 filter is load-bearing for selecting the standard representation; the remaining supplied kernel is the commutant construction itself plus the Latin/identity/associativity validation. The Latin/identity/associativity asserts are pure validators (removing them changes no output on valid tables) — the next real cut is partial/noisy tables, not assert removal.

**2. Eliminated.** "Recovery depended on a lucky commutant seed" (20/20 refutes); "minimality recovers the compiled rep" (min faithful dim is 3≠4 for A5); "dim==4 is redundant given faithfulness" (multiple faithful dims coexist).

**3. Uncertain.** Whether the commutant idea can be motivated without representation theory; partial-table recovery threshold; k/P knee shape (no data yet).

**4. Objective improved.** Scientific understanding (learnability mapping) + efficiency (runtime baseline). No capability or generalization gain claimed.

**5. Competitive position.** Reference eval profile (`runtime_profile_d32_cpu.json`): 14.8k tok/s eval, 3.9 ms/step at batch 64, CPU single-thread fp32, 280,838 params. Training throughput not yet profiled. Framework status: matched baselines exist in `bench/run.py` (GRU/LSTM/GatedDeltaNet/Transformer, identical data+seeds); no external/LM harness exists — `brain/` holds mixed-language public-domain books with no tokenizer or data pipeline, so micro-LM prerequisites are tokenizer + corpus pipeline + LM head + held-out protocol, all unbuilt.

**6. Next + cost.** (a) k/P sweep design: P∈{8,16,48} × d∈{8,16,32} at 3000-step/batch-64 on GPU ≈ 9 runs × ~13 min — needs GPU campaign relaunch (approval required; this is the substantial-compute gate). (b) L2 partial-table cut: mask X% of table entries, test recovery vs completion — CPU-only, no approval needed. (b) runs next; (a) waits for approval.

## Iteration 4 (2026-12-12): partial-table boundary + LM infrastructure + training cost

**1. Discovered (L2 cut 2, `l2_partial.py`, `l2_partial.json`).** The exact-table requirement belongs to the method, not just its validators. Validator-free reruns still fail at ≥0.5% noise (18 of 3600 A5 entries): the spectral search finds no faithful 4-D subspace at all. Cluster tabulation shows why — all eigenspaces fragment to 1-D, so the degenerate structure the method reads ceases to exist. Omission (1% masked) fails at the Latin asserts with no partial-table regime whatsoever. Approximate recovery would need a different object (e.g. near-degenerate subspace clustering), not a relaxed threshold — recorded as the open variant, not attempted. L2-without-exactness is a dead end for this method family.

**2. Eliminated.** "Validators are the bottleneck; the spectral core is robust" (both fail identically); "partial tables suffice for the commutant method" (no partial regime exists).

**3. Uncertain.** Whether any experience-side signal (e.g. cycle-consistency of composed transitions) could play the exactness role a learner would need; k/P knee shape; whether byte-LM (no vocab bands) induces any gate selectivity at all.

**4. Objective improved.** Scientific understanding (ceiling characterized to its boundary) + competitive infrastructure (LM pipeline validated end to end, 4 corpus tests green).

**5. Competitive position.** Byte-LM smoke (300 steps, len 64, batch 32, CPU): GRU:64 loss 2.53 / next-byte acc 0.284 in 6 s (~100k train tok/s); N5k:64 loss 2.73 / acc 0.241 in 63 s (~9.7k train tok/s) — N5k trains ~10× slower per token on CPU (per-step Python loop + BPTT vs fused kernels), measured not yet optimized. Eval-only profile stands (14.8k tok/s). Projection: a 20k-step len-128 batch-64 run (164M tokens) costs ~28 CPU-min for GRU vs ~4.7 CPU-hr for N5k; GPU figures unmeasured — training profile on CUDA is the next runtime gap. Prereqs remaining for a real LM comparison: tokenizer decision (bytes now, subword later), larger corpus, GPU training throughput, held-out protocol already built (`lm/corpus.py` manifest + guard gap + disjointness test).

**6. Next + cost.** L2 is closed for this method family pending the near-degenerate-clustering variant (CPU, unstarted). Autonomy questions now lead: (Q-A) In byte-LM there are no vocab bands — does the write gate learn selectivity, stay open, or collapse? Smoke-scale runs decide (CPU tens of minutes). (Q-B) Can cycle-consistency of composed transitions replace exact-table validation as the experience-side exactness signal? Analysis first. (Q-C) Multi-environment milestone: same N5k arch on MQAR + byte-LM, compare gate/write statistics across environments — one specialization everywhere, or different ones? No new full-budget campaigns proposed; k/P sweep stays parked.

## Iteration 5 (2026-12-12): value of adaptation in byte-LM

**1. Discovered (`lm_ablate.py`, `lm_ablate_n5k64_100.json`; 3k-step N5k:64 vs GRU:64).** Plasticity earns its keep but only locally: intact 0.389 vs no-write 0.305 (+8.4pp) at every length, while zeroing the store every 32 steps costs 0.001 (0.3884 vs 0.3894). The medium uses fast weights as a short-horizon cache, not as persistent long-range memory. no-write and frozen-store are identical to 4 decimals at all lengths — decay without a write stream is a no-op here. Q-A partially answered: the gate IS selective on band-free bytes (mean ~0.05, ~87% firmly closed, ~1% open), but the basis of that selectivity (which bytes, which contexts) is unmeasured. Length scaling is flat for both models and for the plasticity delta (L64 +8.4, L128 +7.9, L256 +8.4) — no evidence yet that adaptation's value grows with context.

**2. Eliminated.** "Plasticity is decorative on natural data" (−8.4pp without it); "the store carries long-range relations" (32-step reset costs nothing); "gate collapses open/closed without bands" (sparse but stable).

**3. Uncertain.** What the byte-gate selects on; whether the GRU gap (~7.7pp at 3k steps) closes, holds, or widens with training; GPU training costs.

**4. Objective improved.** Capability (first causal localization of plasticity's contribution on natural data) + competitive measurement (matched 3k-step comparison, training-cost ratio).

**5. Competitive position.** 3k steps CPU: GRU:64 0.449/0.453/0.460 in 56 s (~108k train tok/s) vs N5k:64 0.372/0.378/0.383 in 616 s (~9.8k tok/s) — 7.7pp behind at 11× the training cost. Step breakdown (N5k:64): forward 94 ms, backward 120 ms, optimizer 1 ms — the unrolled per-step Python loop is the cost, not the optimizer. The machinery is not yet justified: plasticity contributes (+8.4pp) but only short-horizon, and a cheaper GRU still wins outright.

**Profiler correction (torch.profiler, CUDA, N5k:64).** The earlier ">99% dispatch overhead from MAC counts" inference was overstated and is withdrawn. Measured per-step: wall 834 ms, GPU kernels 181 ms total (22% busy), memcpy 0.75 ms, autograd CPU 87 ms. Top kernels are all tiny elementwise/index/select ops plus small cublas splitK reductions — no large GEMMs. Conclusion stands in weaker form: the step is launch-bound and Python-bound (~78% non-kernel), not math- or bandwidth-bound (memcpy negligible), and GRU's fused kernels hit 343k tok/s on the same GPU (68×). Optimization avenues that preserve the math (fusion, graphs, compiled recurrence) address the measured bottleneck; the exact kernel-vs-gap split within the 78% needs finer instrumentation before spending on custom kernels. Profiler script kept as `profiler_attrib.py` (note: kineto USDT lines on stderr trip PowerShell error detection; the JSON itself is complete).

**6. Next + cost.** (a) Gate-basis analysis on bytes: per-token and per-context acceptance from saved eval traces (CPU minutes, read-only). (b) Longer smoke (10k steps) to test gap trajectory — ~35 CPU-min N5k, propose before running. (c) GPU training profile (needs CUDA env measurement). No campaigns launched; sweep still parked.

## Iteration 6 (2026-12-12, in progress): adaptive environments design + functional timescales

**Designs (no new compute yet; ordered by cost).** All reuse the frozen-vs-plastic ablation pattern that worked in Iteration 5 (intact / no-write / frozen / reset), so each environment directly extends an established measurement instead of inventing a new one.

- **E1 regime shift (cheap, CPU).** Train on English bytes, switch the stream to German bytes mid-evaluation (both present in `brain/`, disjoint vocab statistics but shared byte alphabet). Measure adaptation speed of intact vs frozen vs GRU over the first K post-shift windows. Tests adapting existing predictions, not recall. Confound to control: raw byte-entropy differs by language — report bits/byte deltas, not just accuracy.
- **E2 recurring blocks (cheap, CPU).** Alternate two disjoint MQAR pair-sets (or EN/DE byte blocks) A-B-A-B during training; compare third-exposure acquisition vs first-exposure (savings score) across intact / no-write / GRU. Tests preservation and reuse; interference shows up as negative savings.
- **E3 rule flip (cheap, CPU).** Mid-training remap of MQAR bindings (the Q1 remap turned into a learning test): does the gate re-specialize, and does the store's direction-lock (Iteration 2 clamp result) slow relearning vs a fresh model? Directly tests adaptive re-specialization — the milestone behavior.
- **E4 multi-demand (medium).** Joint S3 + MQAR already exists in-bench; add byte-LM as a third stream with alternating batches under a fixed step budget. Tests resource organization under competition. Requires the 10k LM baseline to be stable first.

**Iteration 6 result (10k exploratory runs + ablations on the 10k checkpoint).** Curves (`lm10k_gru64_100.jsonl`, `lm10k_n5k64_100.jsonl`, loss in nats): GRU descends 2.40→1.46 steadily through 10k steps; N5k descends 2.72→1.76 by 6k then plateaus (~1.76–1.82 to 10k). Different curve shapes, not just different speeds. At equal tokens (20.2M) the gap is 0.36 nats (0.51 bits/byte); at equal compute (180 s) it is GRU-10k vs N5k-~900-steps, roughly 1.46 vs ~2.6 nats. Final accuracies: GRU 0.479/0.487/0.494 vs N5k 0.408/0.417/0.420; N5k cost 2032 s vs 180 s (11.3×).

**1. Discovered.** Plasticity's contribution GREW with training (+8.4pp at 3k → +12.6pp at 10k) while the accuracy gap persisted — adaptation matters more the longer training runs, but the store still shows no long-horizon dependence (reset-32 costs 0.002 at 10k). Boundary specialization sharpened in sparsity (gate closed 87%→94%, mean 0.05→0.024) with the same boundary preference (nonprint 0.241 > ws 0.158 > punct 0.093 >> alpha 0.010; multibyte sequences lead at 10k, whitespace led at 3k — the boundary set is stable, the leader shifted). The gate answers the reviewer's three questions: selective yes, persistent no (in this task), economical no (cost is per-step regardless of the 94% closed rate).

**2. Eliminated.** "N5k catches up with equal tokens" (plateau at 6k vs GRU still descending); "specialization was a 3k transient" (rank order preserved at 10k); "the gap is pure speed" (different curve shapes imply an optimization or capacity difference, not just clock rate).

**3. Uncertain.** Whether the plateau is optimization (per-step loop, AdamW settings tuned for GRU-scale updates), capacity (N=64), or objective (local-statistics dominance); which of E1–E4 will show long-horizon S-dependence.

**4. Objective improved.** Capability (plasticity value grows with training; boundary mechanism stable) + competitive measurement (curves on both axes, ablations on the trained checkpoint).

**5. Competitive position.** N5k trails by 7pp at 11.3× cost with a plateauing curve — the machinery is further from justified than at 3k on pure prediction, but its contribution (+12.6pp, all short-horizon) is larger. The three-specializations distinction holds: learned boundary-specialization, no adaptive re-specialization yet.

**6. Next + cost.** E1 regime-shift (EN→DE bytes, CPU tens of minutes, uses existing corpus + ablation harness) is the cheapest test of whether the boundary mechanism transfers or re-specializes — run next, no approval needed (within approved gate-basis scope). E3 rule-flip design queued behind it. No full-budget campaigns; sweep parked.

## Iteration 8 (2026-12-12): E2 savings + E3 rule-flip (fixed 32-pair sets)

**E2 design note.** The first E2 attempt (16 fixed pairs) ceilinged by step 100 in all arms — no measurable transient (recorded as a design failure, not a result). Hardened to 32 pairs at length 128 with 25-step probes; the intact-arm partial output from an interrupted run reproduced exactly (A1 0.19/0.74, finalB 0.63), confirming determinism of the finding below.

**1. Discovered (`e2_savings.py`, `e2_savings.json`; `e3_flip.py`, `e3_flip.json`).** Savings exist but belong to slow weights, not plasticity: A2 reaches 1.0 by step 25 in ALL arms (intact, no-write, GRU) against A1 curves needing 75–100+ steps — re-acquisition is 3–4x faster everywhere, including the recurrent-only control. E3 agrees: continued (standard->flipped) hits 1.0 by step 25 while fresh needs ~75–100. Plasticity's distinctive signatures point the other way: (a) forward transfer — intact learns novel set B far faster after A (B[25] 0.61 vs A1[25] 0.19) while no-write starts B slower than A1 (0.03 vs 0.14); (b) catastrophic forgetting — intact ends at finalB 0.63 (replicated across runs: 0.6675 then 0.6315) while no-write and GRU hold 1.0/1.0. The fast machinery accelerates new acquisition and erases old associations in slow weights; the slow-weights-only arm reuses without forgetting.

**2. Eliminated.** "Savings require plasticity" (no-write saves equally); "plasticity protects prior knowledge" (only the plastic arm forgets); "relearning needs ~100 steps" (continued needs <=25; E3 fresh needs ~100).

**Correction to the E3 claim (unrelated-prior control, `e3_flip_unrelated.json`).** Prior-B-then-flipped-A reaches 0.73 at step 25 vs fresh 0.28 vs same-prior 1.0. The 4x speedup decomposes: ~0.45 from warmup/general prior (continued-unrelated vs fresh, same optimizer state carried over — confounded, not pure knowledge), ~0.27 relevance-specific (same vs unrelated prior, both warmed up). The Iteration 8 "relevant experience" reading was overstated; most of the early boost needs no relevant content. An optimizer-reset control is still required to separate warmup from knowledge.

**3. Uncertain.** Whether B-forgetting is gate-driven (write policy from A misapplied) or slow-weight overwrite via plastic-shaped gradients — separable by freezing gates at the A→B boundary (queued probe); whether E3's speedup is relevant-prior vs more-total-training (unrelated-prior control queued).

**4/5. Objectives and position.** Sharpest mandate result so far on the state-vs-capability distinction: the medium re-specializes fast (E3 <=25 steps, E2 forward transfer) but cannot hold two specializations (B forgotten). Adaptive re-specialization: partially demonstrated (fast); adaptive organization (keep both): absent. Competitive reading unchanged — GRU acquires fastest from scratch (0.97 at step 25) and forgets nothing.

**6. Next + cost.** Gate-freeze-at-boundary probe (does intact keep B if the gate is locked at A→B? distinguishes gate vs gradient cause; short retrain, CPU). Then the unrelated-prior control for E3. No new campaigns; sweep parked.

## Iteration 9 (2026-12-12): E4 lifecycle — gate freeze + accessibility split

**Procedural note.** E4 launched without `--probe-every 25` (default 100), so all acquisition curves ceilinged from the first probe —gatefrozen/staticgate learning-speed comparisons are lost. The final-eval answers below do not need transients. Rerunning only for curve shapes is deferred as low value.

**1. Discovered (`e4_lifecycle.py`, `e4_lifecycle.json`).** (a) Gate freeze does NOT rescue B: gatefrozen ends at 0.58 vs intact 0.63 — the forgetting is slow-weight overwrite via plastic-shaped gradients, not B-phase gate re-specialization. (b) A random static gate forgets LESS (0.77) than the learned gate: active learned writing drives more interference, consistent with (a). (c) Accessibility split: the same intact weights score B=0.63 with writes on but B=0.007 with writes off, while A=1.0 under both. B's trace is retrievable only through live plastic dynamics; A's survives without them. Storage loss vs accessibility loss is now measured, not hypothesized: A is consolidated (dynamics-independent), B is accessible-only-through-plasticity. (d) No-write eval of all arms gives A=1.0 — the slow weights hold A in every case; only B's status varies.

**2. Eliminated.** "Gate re-specialization causes forgetting" (frozen gate forgets equally); "B's trace is erased" (intact dynamics retrieve it at 0.63); "a learned gate is needed for acquisition" (static random gate learns all phases to 1.0 — with the E2 caveat that the learned gate does accelerate transfer to novel sets, 0.61 vs 0.03 at B[25]).

**3. Uncertain.** Whether B's dynamics-dependent trace can be converted into dynamics-independent storage (the consolidation question, now precisely posed); whether the static gate's lower interference generalizes. Resolved by code inspection (no run needed): every training phase builds a fresh AdamW, so all transfer-speed comparisons already start phase 2 with reset optimizer state — the warmup-vs-knowledge split (E3: 0.45 general vs 0.27 relevance-specific) is about weights, not optimizer carryover. Queued reset control cancelled as redundant.

**4/5. Objectives and position.** The lifecycle now has measured stages: acquisition (all arms), stabilization (A: dynamics-independent; B: dynamics-dependent only), coexistence (fails: B overwritten), reactivation (works via plasticity, fails without it). No arm demonstrates consolidation of B or multi-set coexistence. The missing CLS leg diagnosis stands: with the fast store wiped per episode and the gate frozen out as the cause, the overwrite happens in slow weights during plastic B-phase training.

**6. Next + cost.** Optimizer-reset transfer control (separates warmup from knowledge; rerun E3 arms with fresh Adam state; CPU, ~20 min). Then a consolidation probe proper: does B survive if A2 is trained with writes disabled (reuse without overwriting)? Both cheap; no campaigns; sweep parked.

## Iteration 10 (2026-12-12): consolidation probe — A2 with writes disabled

**1. Discovered (`e2_savings.py --arms n5k_intact --a2-nowrite`, `e2_consolidation.json`).** Relearning A without writes still reaches 1.0 — but B ends at 0.03, far worse than intact A2's 0.63. Disabling writes does NOT save B; the overwrite happens in slow weights regardless, and removing the fast path makes it total. Inverted reading: fast plasticity during relearning partially SHIELDS old knowledge (0.63 retained vs 0.03 without it), even though it also drives acquisition that ultimately displaces B. The "reuse without overwriting by gating plasticity" hypothesis is refuted in this form; the shield hypothesis (fast weights absorb relearning that would otherwise fully overwrite slow weights) replaces it.

**2. Eliminated.** "Write activity during A2 causes the forgetting" (no-write A2 forgets more); "slow weights alone retain B under relearning pressure" (0.03 without writes).

**3. Uncertain.** Whether the shield effect scales (partial B protection vs full coexistence); what fraction of relearning the fast path absorbs; whether capped/plasticity-limited A2 preserves B while still re-acquiring A.

**4/5. Objectives and position.** First result where the adaptive machinery's net effect on preservation is positive relative to the non-plastic control of the same relearning — though absolute retention (0.63) still trails the no-write-from-scratch arm's 1.0/1.0. The tradeoff sharpens: plasticity accelerates acquisition AND cushions forgetting, but causes the interference it cushions against. No architectural change proposed; the mechanism to understand is now the division of relearning between fast absorption and slow overwrite.

**6. Next + cost.** Partial-plasticity A2 (cap write magnitude rather than binary on/off; tests the shield dose-response; CPU). Then revisit whether any coexistence regime exists. No campaigns; sweep parked.

## Iteration 11 (2026-12-12): E5 online capability — plasticity necessary, not just helpful

**Design note.** E2/E3 used fixed bindings, and the scramble probe (`memorization_probe.py`: scrambled-study accuracy 1.0 = normal) proved those runs measured slow-weight memorization, not computation. E5 samples fresh bindings every episode, so memorization is impossible — the study phase must be read. This supersedes E2/E3's savings/forgetting numbers as capability evidence (they stand only as association-memory results). Generator issues fixed in passing: values now sampled without replacement (audit found 1 overlap), full args in metadata, default length guarded.

**1. Discovered (`e5_online.py`, `e5_online.json`; P=16 online, N=64, 800 steps/phase).** Only the plastic path learns: intact A1 climbs 0.00@200 → 0.34@400 → 0.68@800 while no-write stays at chance (0.002) in every phase and GRU:64 stalls at 0.05 despite 58k params vs 38k. Plasticity is NECESSARY here, not merely helpful — the slow-only control learns literally nothing. Interference is real at capability level: B-phase (flipped, barely learnable: 0.06 at 800) knocks standard-order skill from 0.68 to 0.13. Relearning is fast and exceeds: A2 rebuilds 0.13 → 0.87, above A1's trajectory. The shield/forgetting pattern from E2 reappears in capability form: B destroys, A2 rebuilds higher.

**2. Eliminated.** "Slow weights alone acquire online binding" (0.002 flat); "matched-param GRU learns it" (0.05); "E2/E3 measured computation" (scramble probe: study-independent); "B-phase preserves A" (0.68 → 0.13).

**3. Uncertain.** Whether GRU:128+ learns it (control is size-matched-ish, not capability-matched); whether flipped is intrinsically harder or A-blocked; whether A2's overshoot (0.87 > 0.68) is transfer or just more total standard-order steps; single seed throughout.

**4/5. Objectives and position.** First capability that ONLY the adaptive path demonstrates among tested arms — the competitive reading flips from all prior iterations: on memorization GRU wins, on online binding GRU scores 0.05. Absolute level (0.87) is modest and slow (800 steps), and efficiency still favors alternatives that cannot do the task at all — which is precisely the "different kind of computation" hypothesis from the mandate. No architectural change proposed.

**6. Next + cost.** Larger-GRU control (decides "plasticity vs scale"; one 800-step run, CPU); B-phase hardness probe (flipped-from-scratch at N=64: is B unlearnable or A-blocked?); A2-overshoot decomposition. No campaigns; sweep parked.

## Iteration 7 (2026-12-12): E1 regime shift (EN→DE bytes)

**1. Discovered (`e1_shift.py`, `e1_shift.json`; frozen 10k checkpoints, matched DE data).** Zero-shot: tie on accuracy (N5k 0.267 vs GRU 0.261, both collapsed from EN levels) but N5k better calibrated (3.06 vs 3.50 nats, 0.63 bits/byte). Plasticity HURTS zero-shot transfer: intact 0.2672 < no-write 0.2739 — EN-learned writes actively interfere in the new regime (frozen == no-write again). The gate basis transfers: boundary preference intact on German (ws 0.38 highest, alpha 0.011), sparser still after adaptation (ws 0.28, nonprint 0.10). Adaptation over 500 matched steps: GRU 2.02→1.69, N5k 2.15→1.88 with a shared data-order bump at step 400 — GRU re-adapts faster and further; post-adaptation gap ≈0.19 nats, similar to the EN gap.

**2. Eliminated.** "Boundary mechanism is English-specific" (ws preference survives the language switch); "the store helps in novel regimes" (it hurts until retrained); "adaptation closes the gap" (same ~0.2-nat deficit after matched relearning).

**3. Uncertain.** Whether longer DE training closes the gap (curves still descending at 500); whether E2 savings or E3 relearning show any persistent-store benefit; whether the calibration edge (0.63 bpb zero-shot) is robust or a one-corpus effect.

**4/5. Objectives and position.** The milestone gets its first data point: one frozen N5k arch operates in both environments with a transferred gate policy but an interfering store — learned specialization, not adaptive re-specialization. The gate generalizes (mechanism transfers); the store does not (content interferes); relearning is slower than the GRU baseline. Competitive position on transfer: tie on accuracy, win on calibration, loss on adaptation speed.

**6. Next + cost.** E2 savings test (A-B-A blocks, same harness pattern, CPU) decides whether anything persistent ever pays; E3 rule-flip decides whether the direction-lock found in Iteration 2 slows relearning. Both cheap; E2 next.

**Functional-timescale analysis (from Iteration 5 data, no new runs).** Four candidate explanations for flat long-horizon dependence: (i) architecture — retention defaults and decay could wash out long writes; (ii) objective — next-byte loss is dominated by local statistics, so long writes earn no gradient; (iii) data — byte streams at 64–256 length carry little exploitable >32-step structure at this corpus scale; (iv) evaluation — reset zeroes S but z/history persist, so the test isolates S-persistence correctly and the null result is real for S. Favored: (ii)+(iii) — GRU shows the same flat length scaling, and neither model gains with length, which points at the task, not the medium. Decisive test: an environment where the payoff is structurally long-horizon (E2's savings score, E3's relearning) — if S still shows no persistent contribution there, (i) is implicated and retention becomes the architectural suspect. This keeps the "short-horizon cache" result as task-relative, not an architectural verdict.
