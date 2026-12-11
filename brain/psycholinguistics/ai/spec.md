# Proposed spec: synthetic-grammar G4 suite (SG-G4)

**What it is.** A task generator for the language form of holding: dependency locality, nesting and interference. It produces token sequences compatible with the RDM vocabulary or a small extended one.

## Generators

| Task | Sequence | Target | Parameters |
|---|---|---|---|
| `agree(d, r)` | HEAD_k, then d fillers containing r "referents" (other head tokens), then the CLOSE token | the matching CLOSE_k | d ∈ 0–32, r ∈ 0–4 |
| `nest(n)` | OPEN_{k1} … OPEN_{kn} then the closers | each correct CLOSE in reverse order | n ∈ 1–6 |
| `interfere(s)` | target HEAD with feature vector f; distractors sharing s features; a cue with features | the target identity | s ∈ 0–2 |
| `surp_loc(p, d)` | next-token predictability p crossed with dependency distance d | per-token loss | p ∈ {0.1, 0.5, 0.9} |
| `garden(t)` | ambiguous prefix; a disambiguating token at position t | the correct interpretation | — |

## Properties to verify (smoke level)

- **G1:** the generators are exact: the target is a deterministic function of the sequence, checked by a reference parser.
- **G2:** the difficulty knobs work: a trivial baseline (n-gram) degrades with d and n as expected.
- **G3:** the surprisal knob is independent of d: an n-gram's surprisal varies with p and not with d.

## Smoke tests

1. **S1** Generate 10,000 sequences per task. **Pass:** the reference parser agrees 100% with the targets.
2. **S2** n-gram (n = 3) baseline. **Pass:** `agree` accuracy falls to chance once d > n.
3. **S3** Surprisal independence. **Pass:** correlation(surprisal, d) < 0.05.
4. **S4 Nagare:** RDM-01 vs HP arms on `agree` and `nest` (owned by the Nagare agent).

**Location when built:** `nagare/rdm/tasks_lang.py` + `nagare/experiments/probes/sg_g4_smoke.py`.
