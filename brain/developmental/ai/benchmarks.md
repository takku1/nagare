# Phase B: developmental benchmarks for Nagare

**DB1 A-not-B.**
- **Input:** an episode of n_A "hide at A" events (key A, value v_A), then "hide at B" (key B, value v_B), Δ filler tokens, then a probe ("where?").
- **Readout:** the B choice rate as a function of Δ and n_A.
- **Predictions:**
  - S-only (RDM-01): B accuracy falls with Δ and n_A;
  - Held Present: flat.
- **Tests:** DP1, DP2, P2/P3.

**DB2 DCCS switch.**
- **Input:** sort by feature 1 for m trials, then a rule token switches to feature 2.
- **Readout:** post-switch accuracy, plus decodability of the active rule from z.
- **Signature:** decodable but not used = the 3-year-old pattern.
- **Tests:** DP3, NP6.

**DB3 Statistical segmentation.**
- **Input:** a continuous token stream of k "words" with TP = 1 within words.
- **Readout:** after exposure, the next-token surprisal at boundaries vs within words, and a word vs part-word familiarity score.
- **Tests:** whether the S write extracts TP structure (DP10).

**DB4 ABA/ABB generalization.**
- **Input:** patterns over training tokens; test on new tokens.
- **Readout:** generalization accuracy.
- **Tests:** abstract variable binding, the boundary of similarity-based learning.

**DB5 Goldilocks.**
- **Input:** sequences with graded surprisal.
- **Readout:** gate or write activity vs surprisal.
- **Prediction:** a surprise-only gate is monotonic; a progress-based or relevance gate is non-monotonic.
- **Tests:** DP9.

**DB6 Bifurcation in training.**
- **Input:** the C2 task.
- **Readout:** the critical delay Δ* over training checkpoints.
- **Prediction:** a jump (DFT-like) vs gradual growth.
- **Tests:** DP4.

**DB7 Acquisition order.**
- **Input:** a multi-task mix with a known input–output spectrum.
- **Readout:** time to competence for each task.
- **Prediction:** order by singular value.
- **Tests:** DP5, DP6.
