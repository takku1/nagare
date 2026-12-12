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

**Result (2026-12-12, `transfer_probe.py`, frozen d32 seed-100 `final.pt`, 64 episodes, eval-only).** Raw numbers (`transfer_probe_d32_100.json`, regenerable in minutes):

| Condition | Accuracy | start | pair-completing | pair-opening | query | filler |
|---|---|---|---|---|---|---|
| original (k,v order) | 1.0000 | 0.574 | 0.707 | 0.019 | 0.003 | 0.001 |
| remapped (v,k order) | 0.0005 | 0.998 | 0.709 | 0.018 | 0.003 | 0.001 |

**Verdict: both pre-registered hypotheses fail in opposite halves.** H-role (gate stays with the k→v surface transition) is rejected: the gate moved with pair completion (0.709 on v→k in remapped, 0.018 on k→v). H-rel (accuracy within 5 points) is rejected: accuracy collapsed to chance (0.0005 ≈ 1/1024).

**Refined hypothesis H-phase (new).** The gate implements a pair-phase acceptance rule — accept the second transition of each study pair — which is relational enough to flip with order but blind to direction. Transfer then fails downstream: the store holds directed transitions (d_{t-1}→d_t) and queries present keys expecting values, so accepted v→k writes build backwards associations the forward query cannot use. Unexplained residue: the study-start gate differs by token band (0.57 on key-start vs 1.0 on value-start) at identical phase — a band/identity component the phase rule does not cover.

**Iteration 2 (queued).** Separate phase from relational completion with aperiodic pairs (random gaps break the odd-t coincidence), and test the band component by swapping key/value vocab halves. Both are eval-only on the same frozen checkpoint. Retraining tests wait for those outcomes.

**Next after Q1.** P15/L2 stripping (remove axiom checks / 4-D selection from table recovery one at a time); k/P pair-count sweep design. Queued, not started.
