# LDGN 5.0 — Typed Core Results

Date: 2026-12-08

## Implemented prototype

`ldgn/v5.py` + `tests/test_v5.py`:

- Bounded-real `RET`, hard discrete selection, unit-phase geodesic interpolation with deterministic antipodes.
- Finite variable-length instruction grammars with completion-aware prefix masks.
- Cost-aware counterfactual advantages.
- Promotion requires semantic equivalence and positive net value.
- Adversarial saturated-gate scan equivalence is independent of the typed execution state it checks.

Status: **5 core tests passing.** This is a semantic implementation proof, not a 5.0 learning result.

## Test audit corrections

- Delayed recall used key `7` with a 4-key codebook; all 16 oracle replays failed with `exec_error:Invalid key_id 7`. Fixed generator now rotates valid keys. This invalidates the earlier 0.0 LDGN delayed-recall claim.
- MQAR and repeated recall were identical at configuration level. Fixed to 8 and 16 pairs respectively.
- TCC-4 99.02% is on 1024 episodes; the final failure subset was 256 episodes (255/256).

## LDGN 3.0 learning update

Canonical state-gated masks and ARM_GUARD made answer-only search-distillation effective:

| Task | Result |
|---|---:|
| TCC-4 L64 / L128 / L256 / L512 | 0.9883 / 0.9961 / 0.9922 / 0.9844 |
| TCC-1 L64 / L256 / L512 | 1.0000 / 0.9961 / 0.9961 |
| TCC-2 L64 / L256 / L512 | 0.9961 / 0.9961 / 1.0000 |
| Corrected delayed recall, delay 64 | 1.0000 |
| MQAR, 8 pairs | 0.9922 at 64 |
| Repeated recall, 16 pairs | 0.9922 at 64 |

Compact hidden-48 policy: **9,435 parameters**, 0.9844 on TCC-4 L512. Multi-seed hidden-48 confirmation is pending.

## Design documents

- [ldgn-v3.0.html](/Z:/ldgn/ldgn-v3.0.html)
- [ldgn-v3.5.html](/Z:/ldgn/ldgn-v3.5.html)
- [ldgn-v4.0.html](/Z:/ldgn/ldgn-v4.0.html)
- [ldgn-v5.0.html](/Z:/ldgn/ldgn-v5.0.html)

## Remaining work

1. Stabilize/expand the 5.0 primitive-discovery ladder.
2. Re-run fixed head-to-head with saved baselines only.
3. Add pointer routing, consolidation, and measured runtime before confirming competitive superiority.
