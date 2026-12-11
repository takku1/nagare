# Phase B: benchmarks for the time-structure

**PHB1 Time-since decoding.**
- **Input:** a stream with marker tokens.
- **Readout:** decode the steps since each recent marker from the state.
- **Prediction:** a retention buffer gives an accurate code up to w and graded beyond it.
- **Tests:** PH3.

**PHB2 Order within the window.**
- **Input:** a sequence of w items.
- **Readout:** "which came first, i or j?"
- **Readout analysis:** accuracy vs separation and recency.
- **Tests:** PH1, PH3.

**PHB3 Postdictive revision (rabbit analogue).**
- **Input:** an ambiguous token at t, disambiguated by a token at t + δ.
- **Readout:** the reported identity of the token at t as a function of δ.
- **Prediction:** revision within the window, none beyond it.
- **Tests:** PH5.

**PHB4 Protention violation.**
- **Input:** a predictable sequence, then a violation.
- **Readout:** a fulfilment-error spike (ε) and its effect on entry or writing.
- **Tests:** PH4.

**PHB5 Retention vs recollection lesion.**
- **Input:** an item followed by a short delay (within w) vs a long delay with interference.
- **Readout:** recall under `freeze_S`.
- **Prediction:** short-delay recall survives (retention); long-delay recall dies (recollection needs S) unless latched.
- **Tests:** PH2; NB1 revisited.
