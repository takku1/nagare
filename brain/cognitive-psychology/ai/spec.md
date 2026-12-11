# Proposed spec: core WM task suite (CWM), generators for B1–B4 and B6

**What it is.** Task generators in the RDM token format for the cognitive-psychology benchmarks that test holding. B1, the retro-cue hold, is the operational G4.

| Task | Sequence | Target | Knobs |
|---|---|---|---|
| `retrocue(P, D, pre)` | P key–value pairs; a cue key (retro-cue); D distractors (BLANK or value tokens); QUERY; op | (value(cue) + op) mod 8 | P ∈ 2–4; D ∈ 0–32; cue before or after the distractors (`pre`) |
| `dms(sim, D)` | sample; D distractors with feature similarity `sim` to the sample; probe | same / different | sim ∈ {0, 0.5, 1} |
| `pi(k)` | k consecutive trials drawing from the same key category, then a category switch | recall | k ∈ 1–4; release on the switch |
| `change(n, D)` | n items; delay D; a probe with one item changed or not | change yes / no; report the changed item | n ∈ 1–8 |
| `serial(L)` | L items; recall in order | per-position output | L ∈ 3–9; lag-CRP from errors |

## Properties to verify

- **C1:** targets are deterministic and checked by a reference solver.
- **C2:** knob monotonicity for a capacity-limited oracle. A K-slot oracle with perfect slots shows step drops at n > K in `change`; a leaky oracle decays with D.
- **C3:** PSY-R readouts (d′, c) are available for every binary task.

## Smoke tests

1. **S1** Reference-solver agreement, 100% on 10,000 sequences per task.
2. **S2** Oracle signatures:
   - a K = 3 slot oracle gives Cowan's K ≈ 3 on `change`;
   - a leaky oracle (λ = 0.9) gives exponential decay in D on `retrocue`.
3. **S3** RDM-01 replication: `retrocue(pre=True)` near the known value and `pre=False` near the known collapse, matching the earlier distractor-order probe within ±5%.
4. **S4** HP arms (owned by the Nagare agent).

**Location when built:** `nagare/rdm/tasks_cwm.py` + `nagare/experiments/probes/cwm_smoke.py`.
