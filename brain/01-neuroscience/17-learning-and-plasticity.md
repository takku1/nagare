# Learning and plasticity

The brain changes itself at every level and timescale. Equations are in `03-math-models/04-plasticity-rules.md`.

## Kinds of plasticity

| Kind | What changes | Timescale | Trigger |
|---|---|---|---|
| short-term facilitation / depression | release probability, vesicle pool | ms – s | recent spikes |
| **Hebbian LTP / LTD** | synaptic strength (AMPA receptor number, spine size) | minutes – lifetime | correlated pre/post activity, NMDA Ca²⁺ |
| **STDP** | strength, by spike-timing order | minutes – lifetime | pre-before-post (LTP) vs post-before-pre (LTD), ~±20 ms window |
| **neuromodulated (three-factor) plasticity** | strength, gated by dopamine, ACh, NE | seconds – lifetime | coincidence leaves an eligibility trace; a later modulator converts it |
| **behavioral-timescale plasticity (BTSP)** | CA1 place fields formed in one trial | seconds-wide window | dendritic plateau potential (Bittner et al. 2017) |
| **heterosynaptic plasticity** | inactive synapses on the same cell | minutes | activity at neighbors; keeps total input balanced |
| **homeostatic synaptic scaling** | all excitatory synapses of a cell, multiplicatively | hours – days | firing rate away from set point (Turrigiano et al. 1998) |
| **intrinsic plasticity** | ion channel densities, threshold, excitability | hours – days | activity |
| **inhibitory plasticity** | inhibitory synapse strength | minutes – hours | maintains E/I balance (Vogels et al. 2011) |
| **structural plasticity** | spine and synapse formation and elimination, axon and dendrite remodeling | hours – weeks | learning, experience |
| **myelin plasticity** | conduction speed | days – weeks | activity |
| **adult neurogenesis** | new neurons (rodent dentate gyrus, olfactory bulb) | weeks | [DEBATED in adult humans] |
| **metaplasticity** | the rules themselves (thresholds for LTP vs LTD) | hours | history of activity (BCM sliding threshold) |

## Molecular core of LTP

1. Glutamate + depolarization open NMDA receptors; Ca²⁺ enters.
2. High Ca²⁺ activates CaMKII (which can autophosphorylate and stay active, a molecular memory switch); moderate Ca²⁺ activates phosphatases (LTD).
3. AMPA receptors are inserted (LTP) or removed (LTD).
4. Late phase: gene transcription (CREB), protein synthesis, spine enlargement. Synaptic tagging and capture lets weak events become lasting if strong events occur nearby in time.

## The stability–plasticity problem

Hebbian learning is positive feedback: strong synapses make cells fire, which strengthens them further. Without counter-forces, networks run away to saturation or silence. The brain combines:
- homeostatic scaling and intrinsic plasticity (slow negative feedback toward a target rate);
- heterosynaptic competition (strengthening some synapses weakens others);
- inhibitory plasticity (E/I balance);
- sliding thresholds (BCM: the LTP/LTD threshold rises with average activity);
- consolidation and sleep (`18-rhythms-and-sleep.md`), which protect important memories and renormalize the rest.

A theoretical puzzle: homeostatic scaling is far slower (hours–days) than Hebbian change (minutes), yet models need fast compensation to stay stable; fast heterosynaptic and inhibitory mechanisms are proposed to fill the gap (Zenke, Gerstner & Ganguli 2017) [LIT].

## Learning at the systems level

| Learning type | Signal | Main substrate |
|---|---|---|
| unsupervised | input statistics | cortex (Hebbian, competitive) |
| reinforcement | reward prediction error (dopamine) | basal ganglia, cortex |
| supervised / error-driven | climbing-fibre error | cerebellum |
| episodic one-shot | novelty, plateau potentials | hippocampus |
| structural / developmental | activity and genetic programs | everywhere |

(Doya 1999 framework.)

## Credit assignment

How does a synapse deep in a network "know" its contribution to an outcome? Backpropagation needs symmetric feedback weights and separate forward/backward phases that brains seem to lack. Proposed biologically plausible approximations [DEBATED]:
- feedback alignment with random feedback weights (Lillicrap et al. 2016);
- three-factor rules with eligibility traces and broadcast or neuron-specific learning signals (e-prop; Bellec et al. 2020);
- predictive coding networks, which approximate backprop with local errors (Whittington & Bogacz 2017);
- dendritic error signals in apical tufts (Sacramento et al. 2018; Payeur et al. 2021);
- equilibrium propagation (Scellier & Bengio 2017).

## Modeling notes

Plasticity rules with equations, stability analyses and ML counterparts are in `03-math-models/04-plasticity-rules.md`.
