# Neurons

## What it is

A neuron is a cell specialized to receive, integrate and transmit signals. Four parts:

| Part | Role |
|---|---|
| **dendrites** | receive input at ~1,000–10,000+ synapses (a cortical pyramidal cell has ~10⁴; a cerebellar Purkinje cell ~10⁵) |
| **soma** (cell body) | nucleus and metabolism; integrates dendritic current |
| **axon initial segment** | where the action potential starts; highest density of Na⁺ channels |
| **axon and terminals** | carries the spike, often branching to thousands of targets; terminals release transmitter |

About 86 billion neurons in the human brain (Azevedo et al. 2009) [LIT].

## How it works: the action potential

1. At rest the membrane sits near −70 mV, set by the Na⁺/K⁺ pump and K⁺ leak channels.
2. Excitatory input depolarizes it. At threshold (≈ −55 mV), voltage-gated Na⁺ channels open, Na⁺ rushes in, and the voltage spikes to ≈ +30 mV in under a millisecond.
3. Na⁺ channels inactivate and K⁺ channels open, repolarizing the membrane; a brief hyperpolarization follows.
4. A refractory period (≈1–2 ms absolute) limits rates and makes the spike travel one way.
5. The spike regenerates along the axon. Myelin makes it jump between nodes of Ranvier (saltatory conduction), raising speed up to ~100× (see `02-glia.md`).

Hodgkin and Huxley's 1952 equations capture this (see `../02-model-families/01-single-neuron.md`).

**Graded vs all-or-none.** Dendrites and somata carry graded potentials; axons carry all-or-none spikes. Information is in spike timing and rate, not spike size. Many neurons (retina, invertebrates) compute with graded potentials and never spike.

## Cell types

Neurons differ in shape, transmitter, genes and firing. Recent single-cell transcriptomics count thousands of types across the brain [LIT].

| Class | Examples | Signature |
|---|---|---|
| **excitatory projection** (glutamate) | cortical pyramidal cells, thalamic relay cells, granule cells | long axons, carry information between areas; ~80% of cortical neurons |
| **inhibitory interneurons** (GABA) | parvalbumin (PV, fast-spiking, perisomatic), somatostatin (SST, dendrite-targeting), VIP (disinhibitory: inhibits SST) | local; shape timing, gain and gating; ~20% of cortical neurons |
| **inhibitory projection** | Purkinje cells, striatal medium spiny neurons | long-range inhibition is how basal ganglia and cerebellum output works |
| **neuromodulatory** | dopamine (VTA, SNc), noradrenaline (locus coeruleus), serotonin (raphe), acetylcholine (basal forebrain) | small nuclei, diffuse projections |
| **sensory / motor** | photoreceptors, hair cells, motor neurons | transduce or actuate |

**Firing patterns.** Regular spiking, fast spiking, bursting, adapting, chattering, rebound firing. These come from different ion-channel mixes and give cells different temporal filters (Izhikevich 2003 reproduces ~20 of them).

**Dale's principle.** A neuron releases the same set of transmitters at all its terminals, so (for fast transmission) it is either excitatory or inhibitory everywhere. Exceptions exist (co-release), but the E/I split is a strong constraint ANNs usually ignore (Cornford et al. 2021) [LIT].

## What it computes

- **Integration and thresholding** of thousands of inputs (the point-neuron view).
- **Dendritic computation:** branches perform local nonlinear operations, so a single pyramidal neuron behaves like a two-layer network (Poirazi et al. 2003) or a deeper one (Beniaguev et al. 2021) [LIT]. See `03-math-models/02-dendrites-and-cable.md`.
- **Coincidence detection** on millisecond scales (auditory brainstem, NMDA receptors).
- **Temporal filtering** via adaptation and resonance (some cells resonate at theta frequencies).

## Modeling notes

- Spike generation: Hodgkin–Huxley, Morris–Lecar, FitzHugh–Nagumo, integrate-and-fire family, Izhikevich (`03-math-models/01-neuron-models.md`).
- Dendrites: cable theory and compartmental models (`03-math-models/02-dendrites-and-cable.md`).
- Cell-type circuits (PV, SST, VIP): E/I network models with several inhibitory populations reproduce disinhibition and context-dependent gain (`03-math-models/05-network-models.md`).
- Statistical descriptions for data: GLMs and LNP models.
