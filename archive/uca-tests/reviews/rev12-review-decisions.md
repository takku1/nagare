# Revision 12: review decisions

## Review 1: "strong as a critique, moderate on novelty"

| Point | Decision | Where / why |
|---|---|---|
| Harmonics vs overtones vs eigenmodes | adopted | Section 4: "harmonic" only for measured integer ratios; otherwise modes |
| Linearization vs non-stationary state | adopted | Section 4: any modal measurement names its basis (eigenvectors of the learned coupling, or DMD/Koopman over a stated window) |
| Phase wrapping and near-zero amplitude | adopted | Section 4: complex coordinates or amplitude-weighted coherence; the spectral readout uses DFT magnitudes |
| Novelty lies in the integration, not the parts | agreed, already stated | Section 0 claims no new mathematics |
| Scoring-table label consistency | not applicable | Refers to a document with a 1.5/5 rubric; revision 12 has no scoring table |

## Review 2: "preserve phase; stop expanding until it learns"

| Point | Decision | Where / why |
|---|---|---|
| DFT magnitudes discard phase | **partly agreed** | Only model D is magnitude-only, and deliberately (an ablation). C, E and F read the raw real-pair state, which keeps phase. Complex DFT and edge products $Q_{ij}=z_i\bar z_j$ added to the full study; the running smoke test is frozen and unchanged |
| Structural vs dynamical modes vs temporal frequencies | adopted | Section 4; eigendecomposition and DMD are diagnostics only |
| Keep the substrate minimal; governance surrounds it | adopted | Section 8 |
| Hypotheses H1-H4 | adopted | Section 8, mapped to smoke gates; H2 needs a win, not parity |
| Stop expanding theory until learnability is shown | agreed | No further spec additions before the smoke report |

### Implementation of review 2

- `osc/models_full.py`: model G (activation + complex DFT) and model H (activation + edge products $z_i\bar z_j$ on each unit's top-8 coupling edges), separate from the frozen smoke models so the smoke run's code hash is untouched.
- `osc/tests/test_models_full.py` (8 tests): G and H roll out exactly the smoke dynamics; edge products equal $z_i\bar z_j$, are unchanged by a global rotation and change under per-unit rotations; the complex DFT separates two signals that have identical magnitude spectra; parameter matching within 15%.
- Dry run (`osc/experiments/dryrun_full.py`, 150 steps, seed 0, numbers decide nothing): the pipeline runs end to end on both tasks with interventions, with matched sizes A=39 hidden, C=48 units, G=H=30 units, all within 7,223-7,298 parameters.
