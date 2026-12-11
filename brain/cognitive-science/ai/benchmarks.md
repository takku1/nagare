# Phase B: cognitive-science benchmarks

**XB1 Systematic binding split.**
- **Input:** a binding task where some key–value combinations never appear in training.
- **Readout:** accuracy on held-out combinations vs seen ones.
- **Tests:** CS2: does S binding generalize to unseen pairings? (It should, since the binding is computed at run time.)

**XB2 Role–filler swap.**
- **Input:** "A rel B" in training; test "B rel A".
- **Readout:** accuracy.
- **Tests:** systematicity.

**XB3 Composition depth.**
- **Input:** chain(k) for k = 1–16.
- **Readout:** accuracy vs k; fit p^k vs the P4 erf form.
- **Tests:** CS11, P4.

**XB4 S capacity law.**
- **Input:** a binding task with P = 1…32 pairs.
- **Readout:** recall vs P; compare with N_max ≈ d/(2 ln(M/ε)).
- **Tests:** CS3, CS4.

**XB5 Power-law forgetting in S.**
- **Input:** pairs stored at varying lags with intervening writes.
- **Readout:** recall vs lag on log–log axes.
- **Tests:** CS8.

**XB6 Ignition bimodality.**
- **Input:** graded-strength inputs.
- **Readout:** a histogram of downstream-use measures; bimodal = ignition.
- **Tests:** CS9, H2.

**XB7 ACT-R-matched tasks.**
- **Input:** the fan effect (facts sharing keys).
- **Readout:** recall latency or accuracy vs fan.
- **Tests:** spreading-activation analogue in S.
