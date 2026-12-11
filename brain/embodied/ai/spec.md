# Proposed spec: closed-loop harness (CL)

**What it is.** A minimal discrete environment wrapper. The model's output token is an action that changes the next input.

## Environment API

`env.reset(seed) -> obs`
`env.step(action) -> obs, reward, done, info`

Observations and actions use the RDM vocabulary (or an extension).

| Env | State | Action | Observation | Target capacity |
|---|---|---|---|---|
| `occlude` | target position on a ring of 8, moving with constant velocity | move the cursor ±1 or 0 | target position, or BLANK while occluded for D steps | holding + protention (EMB1) |
| `look` | a cue shown once | LOOK (cost c) or answer at the probe | cue or BLANK | hold vs re-sample (EMB2) |
| `contingency` | hidden permutation σ mapping action → next obs | any of 4 | σ(action) | action-conditioned prediction (EMB3) |
| `marker` | as `look`, plus a PLACE action that leaves a persistent marker in the obs | PLACE / answer | — | external memory (EMB4) |

## Smoke tests

1. **S1 Determinism.** The same seed and action sequence give identical trajectories.
2. **S2 Oracle policies.** Scripted optimal policies reach the expected reward: `occlude` error 0 with perfect extrapolation; `look` follows the analytic trade-off.
3. **S3 Random policy baseline.** It gives chance-level reward. **Pass:** the oracle beats random by ≥ 5σ.
4. **S4 Nagare** (owned by the Nagare agent): wrap an RDM arm as a policy (output logits → action), trained with REINFORCE or with supervised imitation of the oracle.

**Location when built:** `nagare/rdm/envs.py` + `nagare/experiments/probes/cl_smoke.py`.
