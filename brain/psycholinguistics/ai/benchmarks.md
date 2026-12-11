# Phase B: psycholinguistic benchmarks (synthetic grammars)

**LB1 Dependency locality.**
- **Input:** a synthetic language with head–dependent pairs separated by d intervening tokens (d = 0–16), with or without intervening "referents."
- **Readout:** agreement accuracy vs d and vs the number of intervening referents.
- **Tests:** PL1, PL3: G4 in language form.

**LB2 Center embedding.**
- **Input:** nested a^n b^n with matched pairs (Dyck-like), n = 1–5.
- **Readout:** accuracy vs depth.
- **Prediction:** a slot architecture caps at about K levels; an S-only one degrades smoothly.
- **Tests:** PL1, K.

**LB3 Similarity interference.**
- **Input:** a retrieval cue with intervening distractors sharing 0, 1 or 2 features with the target.
- **Readout:** accuracy and attraction errors.
- **Tests:** PL5.

**LB4 Surprisal vs locality dissociation.**
- **Input:** manipulate the predictability of the next token (surprisal) independently of dependency distance.
- **Readout:** loss per token.
- **Prediction:** HP arms reduce the locality cost and leave the surprisal cost unchanged.
- **Tests:** PL3, PL4.

**LB5 Garden-path reanalysis.**
- **Input:** a temporarily ambiguous prefix where a late token forces a reinterpretation.
- **Readout:** error at disambiguation; recovery.
- **Tests:** PL6: release cost.

**LB6 Missing-verb illusion.**
- **Input:** doubly nested structures with one closer missing.
- **Readout:** the model's acceptance.
- **Prediction:** lossy memory gives the illusion.
- **Tests:** PL7.
