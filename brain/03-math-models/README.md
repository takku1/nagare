# Mathematical models of the brain and brain activity

A reference to the main mathematical models in computational neuroscience, from ion channels to the whole brain, plus learning, inference, coding and measurement. Each file gives the equations, what behavior they produce, what they are used for, and their limits.

## Ladder of abstraction

| Level | Variable | Typical model | File |
|---|---|---|---|
| molecules / channels | gating probabilities | Hodgkin–Huxley kinetics, Markov channel models | `01-neuron-models.md` |
| compartment / dendrite | voltage along a cable | cable equation, multi-compartment models | `02-dendrites-and-cable.md` |
| synapse | conductance, release state | kinetic synapses, Tsodyks–Markram | `03-synapse-models.md` |
| single neuron | voltage, spikes | HH, FitzHugh–Nagumo, Morris–Lecar, LIF, AdEx, Izhikevich, QIF | `01-neuron-models.md` |
| plasticity | weights | Hebb, Oja, BCM, STDP, three-factor, homeostatic | `04-plasticity-rules.md` |
| network of neurons | spikes or rates of N cells | balanced networks, random RNNs, rate networks | `05-network-models.md` |
| population | mean rate | Wilson–Cowan, Jansen–Rit, neural mass, exact mean field | `06-population-and-neural-mass.md` |
| oscillators | phase, amplitude | Stuart–Landau, Kuramoto, phase reduction, PING | `07-oscillator-models.md` |
| continuous tissue | field over space | Amari, Wilson–Cowan fields, Robinson corticothalamic | `08-neural-fields.md` |
| memory states | attractor landscape | Hopfield, ring and line attractors, integrators | `09-attractor-networks.md` |
| whole brain | regional activity on a connectome | The Virtual Brain, Hopf model, DCM | `10-whole-brain-models.md` |
| behavior: learning | values, policies | Rescorla–Wagner, TD, actor–critic, successor representation | `11-reinforcement-learning.md` |
| behavior: inference | beliefs | Bayesian observers, predictive coding, active inference, drift diffusion | `12-bayesian-and-predictive.md` |
| codes | information | rate, temporal, population, efficient and sparse coding | `13-neural-coding.md` |
| regimes | order parameters | criticality, avalanches, chaos, metastability | `14-criticality-and-regimes.md` |
| measurement | signals | spikes, LFP, EEG/MEG, fMRI, calcium; spectra, phase, dimensionality reduction | `15-measuring-brain-activity.md` |
| brain-inspired ML | trainable models | spiking nets, fast weights, plastic nets, NCA, neuromodulated RNNs | `16-brain-inspired-ml.md` |

## Choosing a level

There is no "correct" level; choose the coarsest model that still contains the mechanism the question depends on. A model of EEG rhythms needs populations, not ion channels; a model of a drug acting on Na⁺ channels needs channels. Reductions between levels (HH → FHN, QIF network → exact neural mass, Stuart–Landau → Kuramoto) are the bridges that let one level's results be checked against another.

The earlier file set `../02-model-families/` covers some of the same models with notes on how each relates to the UCA fabric.
