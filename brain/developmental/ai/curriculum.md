# Phase B: a developmental curriculum for Nagare

These are environments of increasing demand, each making one capacity *useful*. They are not modules to install. The order follows DP14: hold → select → compose → regulate.

| Stage | Environment | What becomes useful | Why the previous stage isn't enough | Exit criterion |
|---|---|---|---|---|
| C0 Habituate | repeated and novel tokens; predict the next | storage (the S write as prediction learning) | — | prediction loss plateau; dishabituation to novel tokens |
| C1 Hold, short | 1 item, delay Δ ∈ {0..4}, no interference | holding over a few steps | storage alone handles short delays | ≥ 0.95 at Δ = 4 |
| C2 Hold vs history (A-not-B) | n_A trials of "item at A," then one "at B," delay Δ | **protected** holding of the newest item against latent S bias | S-only systems answer A (latent history) | B-accuracy flat in Δ (P3) vs falling (P1/P2) |
| C3 Hold under interference | distractors after the cue (G4 / B1 retro-cue) | gating: closing to interference | leaky holds are erased (C1 bound) | ≥ 0.95 at D = 16 with distractors after the query |
| C4 Select | K+1 candidates; a cue says which matters later | ρ: relevance-based entry | salience gating hits the P2 bound | the oracle cue is faded (DP12 scaffolding) |
| C5 Compose | chain(k) over held items | operations on held content | holding without composition | P4 curve with ρ near 1 |
| C6 Switch / regulate (DCCS) | a rule held, then switched without notice | release γ; using a rule against practised responses | holds without release perseverate | low perseveration after a switch; rule decodable *and* used |
| C7 Monitor | multiple slots, overwrites possible | the occupancy and currency monitor (P5, NP9) | blind writes overwrite | measured overwrite rate below the P5 birthday rate |

**Training regime:**
- Interleave earlier stages (DP11: skills fade without use).
- Fade oracle signals (DP12).
- Record training curves for bifurcations (DP4).
- Treat a growing memory window as an ablation, not a default (DP13).

**First stage to implement:** C2, the A-not-B task (`benchmarks.md` DB1). It runs on RDM-01 with a small task generator, and it tests DP1 directly.
