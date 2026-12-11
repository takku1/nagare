# How the brain works: a component map

A general neuroscience reference, organized from parts to systems to theories. It does not depend on rev15. Every file has the same shape:

1. **What it is**: anatomy and the key numbers.
2. **How it works**: mechanism, at the level a model builder needs.
3. **What it computes**: the functional role, with the main evidence.
4. **Modeling notes**: which mathematical models describe it, pointing into `03-math-models/`.

Paths in these files are relative to `brain/`. Numbers are for the adult human unless stated, and are order-of-magnitude reference values with sources in `../sources.md`. Labels: [LIT] textbook or review consensus, [DEBATED] active controversy, [V]/[K]/[!] source verification status.

## Map

| Level | File | Covers |
|---|---|---|
| **Parts** | `01-neurons.md` | neuron anatomy, the action potential, cell types, counts |
| | `02-glia.md` | astrocytes, oligodendrocytes and myelin, microglia, the tripartite synapse |
| | `03-synapses.md` | chemical and electrical synapses, release, short-term and long-term plasticity |
| | `04-neurotransmitters-and-receptors.md` | fast transmitters, neuromodulators, neuropeptides, receptor families, drug actions |
| **Layout** | `05-anatomy-overview.md` | divisions of the nervous system, white and grey matter, the main loops |
| **Systems** | `06-cortex.md` | layers, columns, areas, the canonical microcircuit, hierarchy |
| | `07-thalamus.md` | relay and gating, first- and higher-order nuclei, the reticular nucleus |
| | `08-basal-ganglia.md` | action selection, direct/indirect pathways, dopamine and reinforcement learning |
| | `09-hippocampus-and-memory.md` | memory systems, place and grid cells, replay, consolidation |
| | `10-cerebellum.md` | timing, prediction, error-driven supervised learning |
| | `11-brainstem-and-hypothalamus.md` | arousal, neuromodulatory nuclei, autonomic and homeostatic control |
| | `12-emotion-and-motivation.md` | amygdala, reward circuitry, interoception, insula |
| | `13-sensory-systems.md` | vision, audition, somatosensation, smell and taste, common principles |
| | `14-motor-systems.md` | motor cortex, spinal circuits, central pattern generators, motor control theory |
| | `15-attention-and-executive-function.md` | prefrontal cortex, working memory, cognitive control, attention |
| | `16-language.md` | language network, speech, hemispheric specialization |
| **Whole brain** | `17-learning-and-plasticity.md` | Hebbian, STDP, three-factor, homeostatic, structural plasticity, neurogenesis |
| | `18-rhythms-and-sleep.md` | oscillation bands and their caveats, sleep stages, what sleep does |
| | `19-development-and-lifespan.md` | wiring, critical periods, pruning, ageing |
| | `20-energy-and-blood-flow.md` | metabolic budget, neurovascular coupling, glymphatics, the blood–brain barrier |
| | `21-large-scale-networks.md` | connectome, hubs, rich club, default mode and other resting networks |
| | `22-theories-of-brain-function.md` | predictive processing, free energy, Bayesian brain, global workspace, IIT, and others |

## The brain in ten numbers [LIT]

| Quantity | Value |
|---|---|
| neurons | ~86 billion (≈16 billion in cerebral cortex, ≈69 billion in cerebellum) |
| non-neuronal cells | ~85 billion (glia ratio ≈ 1:1 overall, not 10:1) |
| synapses | ~10¹⁴–10¹⁵ |
| mass | ~1.3–1.4 kg, ~2% of body mass |
| power | ~20 W, ~20% of resting metabolism |
| cortex thickness | ~2–4 mm, six layers in neocortex |
| conduction speed | ~0.5–120 m/s (unmyelinated to large myelinated axons) |
| typical firing rates | ~0.1–10 Hz mean in cortex; bursts to hundreds of Hz |
| synaptic delay | ~0.5–1 ms per chemical synapse |
| neuromodulator neurons | a few hundred thousand in total, projecting to the whole brain |

## Five ideas that recur across every file

1. **Recurrence everywhere.** Almost every projection has a return path (cortex ↔ thalamus, cortex → basal ganglia → thalamus → cortex, cortex ↔ hippocampus, cortex → cerebellum → thalamus → cortex).
2. **Few broadcast signals tune many local circuits.** Small brainstem and basal-forebrain nuclei set gain, plasticity and state everywhere.
3. **Learning comes in kinds.** Unsupervised (cortex, Hebbian), reinforcement (basal ganglia, dopamine), supervised/error-driven (cerebellum), fast episodic (hippocampus) [LIT] (Doya 1999).
4. **Stability is actively maintained.** Homeostatic plasticity, E/I balance, sleep and glial support keep a plastic system from running away.
5. **Energy is a hard constraint.** Sparse firing, short wires and efficient codes are the brain's response to a 20 W budget.
