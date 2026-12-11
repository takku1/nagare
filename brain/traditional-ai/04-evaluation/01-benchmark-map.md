# Benchmark map: the brain/ battery ↔ ML benchmarks

The brain/ battery (`../../SPECS.md`, EL battery) against existing ML benchmarks, and what each existing benchmark cannot measure.

## Mapping

| brain/ test | What it isolates | Closest ML benchmark | What the ML benchmark misses |
|---|---|---|---|
| **B1 retro-cue G4** (CWM) | holding a cued item through distractors, no key at use | needle-in-a-haystack; MQAR; BABILong | the query names the item (a key), so lookup solves it; no cache cap |
| **NB1** amnesia vs wipe | which carrier holds the content | none | — |
| **DB1** A-not-B | leaky vs latched hold against history | in-context pattern override tests | the Δ\*(n_A) curve |
| **AB2** future need | value-driven selection | KV-eviction evaluations (LongBench, RULER under budget) | separation of salience from future use |
| **chain(k)** | composition depth p^k | multi-hop QA; "Faith and Fate" tasks | whether cleanup flattens the decay |
| **LB1** agreement over distance | language-form holding | Linzen-style agreement; BLiMP | distance × interference crossing with bounded memory |
| **CL** environments | hold vs re-sample under cost | agent benchmarks (SWE-bench, WebArena), memory benchmarks (LongMemEval, AgentMemBench) [V] | an explicit re-sample cost |
| **HPM-RS** battery | regime signatures | none unified | — |
| **PSY-R** readouts | d′, c, meta-d′ | calibration (ECE); 2026 meta-d′ preprints [V] | routine reporting of d′ and c separately |
| **VSA-slot V2** systematicity | held-out role–filler combinations | SCAN, COGS | holding under a capacity limit |
| **RPB T1–T3** | time-since, order, revision | positional probing | revision window |
| **OBE GB4** | capacity counted in groups | none | — |

## The three changes that turn an ML benchmark into a brain/ test

1. **Remove the key.** The query at use time must not name the held item (retro-cue after the cue, not a needle query that matches the needle text). Otherwise any storage system passes.
2. **Cap the memory.** Fix a state or cache budget smaller than the episode. Otherwise nothing has to be chosen.
3. **Price re-reading.** Charge for tool calls, re-reads or cache entries. Otherwise holding never has value (embodied EM4).

Any existing long-context or agent benchmark can be modified this way. RULER and BABILong are the easiest starting points because they are synthetic and length-controlled.

## Run order for a conventional study

1. Harnesses: CWM generators, PSY-R, LPH hooks (all standalone).
2. HPM-RS standalone (NumPy) to fix expected regime signatures.
3. Small models (d ≤ 256) on the EL ladder with the fixed battery, matched parameters and memory.
4. Elaboration of a pretrained hybrid LLM with slot layers; rerun the battery with the three changes above applied to RULER / BABILong.
5. Agent setting: CL `look` and costly-tool variants of a memory benchmark.

## Reporting standard

Every number with: seed distribution (≥ 5), the memory budget, d′ and c where binary, error types, and the canon check (an n-gram / recency / lookup baseline under the same budget).
