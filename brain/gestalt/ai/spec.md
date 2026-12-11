# Proposed spec: organization-before-entry stage (OBE) and the U measure

**What it is.** A grouping stage that turns raw tokens into groups before slot entry, so that slots hold groups (GP2). It comes with an operational measure of organization U (cut stability plus fit to the grouping laws).

## Definitions

- **Affinity:** A_ij = exp(−d_t(i,j)²/2σ_t²) · exp(−d_f(i,j)²/2σ_f²) · c_ij.
  - d_t is temporal or ring distance (proximity);
  - d_f is feature distance (similarity);
  - c_ij = 1 + κ·[the same motion or update sign] (common fate).
- **Grouping:** a normalized-cut or spectral partition of A into groups G_1…G_m. As an alternative, a slot-attention-style competitive assignment.
- **Entry:** groups, not tokens, compete for the K slots. A slot holds a group summary (bundle; see the VSA-slot spec).
- **The U measure:**
  - **cut stability:** the mean adjusted Rand index (ARI) of partitions under small affinity noise;
  - **law fit:** the correlation of A with the grouping-law predictors;
  - U = stability × fit.

## Properties to verify

- **O1 Distance law:** P(grouped) falls with d_t as a logistic or exponential in distance (cf. Kubovy).
- **O2 Cue additivity:** proximity and similarity combine additively in log-odds (GB2).
- **O3 Capacity in groups:** with grouped inputs, slot capacity counts groups (GB4): n items in g groups behave like g items.
- **O4 Multistability:** at balanced cues, the partition flips across noise seeds with a roughly gamma-distributed dwell time if dynamics are added (GB6).

## Smoke tests (standalone NumPy)

1. **S1** Synthetic dot sequences with planted groups. **Pass:** ARI ≥ 0.9 at clear separation; graceful decline as separation shrinks.
2. **S2** Additivity. **Pass:** a logistic fit of P(grouped) on the two cues has an interaction term that is not significant.
3. **S3** Capacity in groups. With a K = 3 slot oracle on grouped vs ungrouped arrays: **Pass:** grouped arrays retain about 3 groups (more items).
4. **S4** Nagare GB4 with OBE vs without (owned by the Nagare agent).

**Location when built:** `nagare/experiments/heldpresent/obe_smoke.py`.
