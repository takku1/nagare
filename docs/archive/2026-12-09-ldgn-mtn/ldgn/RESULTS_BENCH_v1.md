# LDGN-Bench v1 — Collected Results and Report

Date: 2026-12-08

## Executive verdict

LDGN is competitively strong on problems that reward exact typed execution and state-dependent instruction selection, and clearly weak on remote retrieval over long delays in the supplied benchmark interface. The evidence does **not** support a general architecture-superiority claim.

- **Confirmed learned execution:** TCC/E1b passes with 99.02% balanced accuracy on 20 fresh confirmation seeds.
- **Autonomous composition:** answer-only REINFORCE remains failed at the tested budgets; the supervision gap is 0.4961.
- **Head-to-head screening:** LDGN leads TCC-1/TCC-2 by roughly 50 percentage points and MQAR/repeated recall by roughly 10–22 points; Transformer leads delayed recall by roughly 97 points.
- **Efficiency:** parameter counts favor LDGN in the screening comparison, but no measured runtime/energy result exists yet.

## 2.1 E1b confirmation

`results/e1b_confirm_metrics.json`, 20 fresh paired seeds, same frozen evaluation sets:

| Arm | L=64 | L=128 | L=256 | L=512 | write precision | write recall | CF pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| state_conditioned | 0.9941 | 0.9932 | **0.9902** | 0.9883 | 0.9950 | 0.9915 | 0.9766 |
| token_only | 0.5000 | 0.5000 | 0.5000 | 0.5000 | — | 0.0000 | 0.0000 |
| mask_only | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — | 0.0000 | 0.0000 |

The 20 seeds are individually identical to four decimals. Paired state-conditioned minus token-only: +0.4902, Holm-adjusted `p = 5e-5`, CI lower bound > 0.

Failure attribution is final in `results/failure_analysis.json`: the state-conditioned system fails exactly one L=256 episode on every seed, the same episode, with an empty first-divergence record. That isolates the residual failure to binding/cleanup retrieval rather than the controller.

## 3. Screening head-to-head (`results/head2head_screening.json`)

Tier: smoke (1 seed / 100 updates) / screening (5 / 750 / 256 examples / last 2 lengths) / confirmation (20 / 2000 / 1024 / 4).

| Task | LDGN | GRU | LSTM | Transformer | SSM | GLA |
|---|---:|---:|---:|---:|---:|---:|
| TCC-1 L=256 | **0.9961** | 0.4922 | 0.5000 | 0.4961 | 0.4992 | 0.5000 |
| TCC-1 L=512 | **0.9961** | 0.4914 | 0.4992 | 0.4984 | 0.4977 | 0.4992 |
| TCC-2 L=256 | **0.9961** | 0.4883 | 0.5000 | 0.4703 | 0.5000 | 0.5000 |
| TCC-2 L=512 | **1.0000** | 0.4914 | 0.5000 | 0.4953 | 0.5000 | 0.5000 |
| recall_mqar | **0.4980** | 0.2906 | 0.2774 | 0.4016 | 0.3383 | 0.3172 |
| recall_rep | **0.4980** | 0.2906 | 0.2774 | 0.3281 | 0.3383 | 0.3172 |
| recall_del | 0.0000 | 0.0695 | 0.0781 | **0.9735** | 0.0797 | 0.0695 |

Paired effects: TCC LDGN−baseline ≈ +0.50 points throughout, CIs above +0.49; recall MQAR LDGN−Transformer +0.096 [0.025, 0.151], repeated +0.170 [0.144, 0.191]. Delayed LDGN−Transformer = −0.974.

Holm-adjusted permutation values in `results/h2h_analysis_screening.json` are not practically informative: with five paired seeds, the smallest two-sided sign-flip raw p-value is ~0.0625, so a 35-contrast family necessarily maps nearly all values to 1.0. Use the effect sizes and intervals as screening evidence; reserve formal significance language for the 20-seed tier.

## 4. Partial P0 battery

No complete battery aggregate exists. Completed screening files: 25 Transformer jobs only, for binary_add, delayed_recall, dyck1, modular_13, and modular_19 (`results/battery_jobs/`).

| Task | L breakdown, mean accuracy |
|---|---|
| binary_add, L=16 | 0.0308 |
| delayed_recall, L=66 | 0.9896 |
| dyck1, L=64 / 128 / 256 | 0.893 / 0.730 / 0.725 |
| modular_13, L=64 / 128 / 256 / 512 | 0.332 / 0.211 / 0.078 / 0.072 |
| modular_19, L=64 / 128 / 256 / 512 | 0.295 / 0.167 / 0.059 / 0.051 |

These are baseline-only partial measurements and should not be quoted as architecture rankings.

## 5. Engineering findings

- SSM correctness bug found by smoke data: division-based scan NaN'd in training. Replaced with a division-free Hillis–Steele associative scan; tests include saturated-gate equivalence and speedup.
- Thread pinning, per-job save/resume, aggregate-from-files, expensive-first scheduling, and batched evaluation are now in the benchmark runners.
- Resume commands:
  - `py -3.12 -u run_head2head.py screening`
  - `py -3.12 -u run_battery.py screening`
- Background runs were stopped on request; saved jobs remain intact.

## 6. Limits and next actions

1. Delayed recall is an LDGN failure at screening: 0.0000 vs. Transformer 0.9735.
2. Audit-arm and standalone GRU runs remain unexecuted.
3. E1c answer-only confirmation remains blocked by failed dev; the 8000-update budget probe is unresolved.
4. Full P0 battery and E2 efficiency measurements remain incomplete.
5. Confirmation should spend only on the winning/closest matchups, with loss-curve validation that screening preserves rankings.
