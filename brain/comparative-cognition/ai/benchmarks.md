# Phase B: comparative benchmarks

**CB1 Heading hold (ring-attractor test).**
- **Input:** a continuous "angular velocity" token stream over T steps, then darkness (blank input) for D steps; probe the heading.
- **Readout:** decoded heading error vs D.
- **Prediction:** an attractor-holding arm is flat in D; a leaky arm drifts or decays.
- **Tests:** CC1, CC2.

**CB2 Path integration.**
- **Input:** a sequence of (direction, distance) steps; probe the home vector.
- **Readout:** vector error vs path length.
- **Prediction:** error grows like a random walk (√length) when holding is correct; it collapses to 0 information when there is a leak.
- **Tests:** CC1, CC7.

**CB3 Anchor recalibration.**
- **Input:** as CB2, plus occasional "landmark" tokens giving the true position.
- **Readout:** error reduction after an anchor.
- **Tests:** CC7.

**CB4 Exact adaptation.**
- **Input:** a step change in mean input level.
- **Readout:** the response returns to baseline (the integral-feedback signature) while still responding to new changes.
- **Tests:** CC6.

**CB5 Sparse-key interference.**
- **Input:** a binding task with P pairs, P growing.
- **Readout:** capacity curve with dense vs sparse-expanded keys.
- **Tests:** CC4.

**CB6 Future-need planning (stretch).**
- **Input:** an episode where a later context (signalled early) makes one item useful; the agent must choose what to hold.
- **Readout:** choice of the item that will be useful later.
- **Tests:** planning; links to ρ.
