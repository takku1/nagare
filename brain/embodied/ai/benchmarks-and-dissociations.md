# Phase B: benchmarks and dissociations

## Benchmarks

**EMB1 Occluded target pursuit (closed loop).**
- **Input:** an agent moves a cursor to follow a target that is hidden for D steps.
- **Readout:** tracking error during occlusion.
- **Tests:** EM1, EM2. Holding plus protention needed.

**EMB2 Hold vs look-again.**
- **Input:** the agent may spend a "look" action (cost c) to re-see a cue, or hold it.
- **Readout:** look rate vs c and vs delay.
- **Prediction:** a rational trade-off curve; an HP agent looks less at the same accuracy.
- **Tests:** EM3, EM4.

**EMB3 Action-conditioned prediction.**
- **Input:** input depends on the agent's action through a hidden lawful mapping that changes between blocks.
- **Readout:** prediction error after a mapping change; recalibration speed.
- **Tests:** EM5.

**EMB4 External-memory control.**
- **Input:** the same task with and without an external "marker" the agent can place.
- **Readout:** internal-holding usage (slot occupancy) drops when the marker is available.
- **Tests:** EM4.

## Dissociations

| # | Dissociation | Test |
|---|---|---|
| EMD1 | internal holding vs external offloading | EMB4: lesion the slots; performance survives only with an external marker |
| EMD2 | open-loop accuracy vs closed-loop control | an arm can pass open-loop G4 and fail EMB1 if protention is not action-conditioned |
