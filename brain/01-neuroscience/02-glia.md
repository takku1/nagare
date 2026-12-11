# Glia

## What it is

Non-neuronal cells of the nervous system, roughly as numerous as neurons (the old "10 glia per neuron" figure is wrong; the overall ratio is ≈ 1:1, varying by region) (von Bartheld et al. 2016) [LIT].

| Type | Location | Main jobs |
|---|---|---|
| **astrocytes** | everywhere in CNS grey and white matter | ion and transmitter clearance, metabolic support, blood-flow control, synapse formation and pruning, possible slow signaling |
| **oligodendrocytes** | CNS white matter | myelin; one cell myelinates segments of many axons |
| **Schwann cells** | peripheral nerves | myelin, nerve repair |
| **microglia** | CNS | immune surveillance, phagocytosis, synaptic pruning |
| **OPCs** (oligodendrocyte precursors) | CNS | new myelin throughout life; receive synapses from neurons |
| **ependymal cells** | ventricles | cerebrospinal fluid |

## How it works

**Astrocytes.**
- Take up glutamate and K⁺ after neural activity, preventing spillover and excitotoxicity.
- Store glycogen and shuttle lactate to neurons during high demand (the astrocyte–neuron lactate shuttle hypothesis) [DEBATED in detail].
- Wrap synapses: the **tripartite synapse** (pre, post, astrocyte). Astrocytes sense transmitter via receptors and respond with slow Ca²⁺ waves (seconds), and may release "gliotransmitters" (glutamate, ATP/adenosine, D-serine) [DEBATED: how much gliotransmission happens in vivo].
- Couple to each other through gap junctions into syncytia that span many synapses.
- Control local blood flow (neurovascular coupling, `20-energy-and-blood-flow.md`).

**Myelin.** Insulation that confines current to nodes of Ranvier, raising conduction speed and saving energy. Myelination is **activity-dependent** and continues into adulthood: learning a motor skill changes white matter. Since speed sets arrival time, adaptive myelination tunes delays so that signals from different distances arrive in sync [LIT; mechanism partly open].

**Microglia.** Survey the tissue continuously; tag and engulf weak synapses during development using complement proteins (C1q, C3), a process tied to activity [LIT].

## What it computes

The settled view: glia are **regulators of the medium**, not fast information carriers. They clear signals, supply energy, set delays, prune connections and repair damage. The open question is whether astrocytes also compute on slow timescales (seconds to minutes), e.g. integrating activity across many synapses and feeding back modulation [DEBATED].

## Modeling notes

Glia are the "medium that regulates the medium", and models usually treat them as slow state variables attached to neurons and synapses:

| Glial function | Typical model |
|---|---|
| astrocyte Ca²⁺ dynamics | Li–Rinzel / De Young–Keizer IP₃–Ca²⁺ models; tripartite synapse models (Volman, Ben-Jacob & Levine 2007) |
| astrocytic regulation of synapses | slow variable integrating local activity and scaling release probability or adding gliotransmitter currents (De Pittà et al. 2011) |
| K⁺ and glutamate clearance | extracellular concentration equations; impaired clearance produces seizure-like dynamics |
| activity-dependent myelination | learnable conduction delays tuned to synchronize arrival times |
| microglial pruning | activity- or complement-dependent synapse elimination in developmental models |
| metabolic support | energy-constrained network models (`03-math-models/13-neural-coding.md`, efficient coding with costs) |

Astrocyte-inspired ML: neuron–astrocyte networks have been proposed as an implementation of transformer-like computation (Kozachkov, Kastanenka & Krotov 2023) [DEBATED].
