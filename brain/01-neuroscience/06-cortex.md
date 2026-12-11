# Cerebral cortex

## What it is

A folded sheet ~2–4 mm thick and ~2,000–2,500 cm² per hemisphere unfolded, containing ~16 billion neurons (Azevedo et al. 2009). About 90% is **neocortex** with six layers; the rest is older three-layered allocortex (hippocampus, olfactory cortex).

## Layers

| Layer | Content | Main connections |
|---|---|---|
| L1 | few cells; apical dendrite tufts, axons | receives feedback and thalamic "matrix" input; site of top-down modulation |
| L2/3 | small pyramidal cells | cortico-cortical feedforward output; recurrent local networks |
| L4 | spiny stellate / granule cells (thick in sensory cortex, nearly absent in motor) | main thalamic input |
| L5 | large pyramidal cells | output to subcortex (striatum, brainstem, spinal cord, higher-order thalamus) |
| L6 | pyramidal cells | feedback to thalamus; gain control of thalamic relay |

Inhibitory interneurons (PV, SST, VIP and others) are in every layer, ~20% of neurons.

## The canonical microcircuit [LIT]

A recurring pattern across areas (Douglas & Martin 2004; Bastos et al. 2012): thalamus → L4 → L2/3 → L5 → outputs, with strong recurrent excitation inside each layer balanced by inhibition. Proposed as a generic computational unit that is repeated and specialized by its inputs. Predictive-coding theories map it onto prediction (deep layers, feedback) and error (superficial layers, feedforward) [DEBATED].

## Columns and maps

- **Columns:** neurons in a vertical column share response properties (orientation in V1, whisker in rodent barrel cortex). Minicolumns (~80–100 neurons) and larger columns (~0.5 mm) are described; how strictly the cortex is columnar is [DEBATED].
- **Topographic maps:** retinotopy (vision), tonotopy (audition), somatotopy (the homunculus in somatosensory and motor cortex). Maps are plastic: amputation or training remaps them.

## Areas and hierarchy

Brodmann's ~52 cytoarchitectonic areas (1909); modern multimodal parcellation finds 180 areas per hemisphere (Glasser et al. 2016) [LIT]. Visual cortex alone has dozens of areas arranged in a hierarchy, splitting into a ventral "what" stream (to temporal lobe) and a dorsal "where/how" stream (to parietal lobe) (Ungerleider & Mishkin 1982; Goodale & Milner 1992).

Gradients run along the hierarchy: timescales of activity get longer from sensory to association areas (Murray et al. 2014), as do spine density and recurrent excitation.

## Dynamics

- **Balanced state:** excitation and inhibition are large and nearly cancel, so neurons fire irregularly and respond quickly (van Vreeswijk & Sompolinsky 1996; `03-math-models/05-network-models.md`).
- **Up and down states** in slow-wave sleep and anaesthesia: alternating periods of activity and silence (~1 Hz).
- **Low firing:** most cortical neurons fire below 1–5 Hz on average; codes are sparse.
- **Traveling waves** cross the cortex at ~0.1–1 m/s.

## What it computes

The cortex builds learned models of the world: sensory representations, motor plans, abstract concepts, language. Its computation depends on its inputs: the same circuit becomes visual when it gets visual input (rewired ferret auditory cortex responded to vision; Sharma et al. 2000). Learning is largely unsupervised and Hebbian, shaped by neuromodulators and by the error signals of other loops.

## Modeling notes

- Point-neuron E/I networks (balanced networks), rate networks, neural fields and neural masses are the standard levels (`03-math-models/`).
- Detailed simulations: Blue Brain neocortical microcircuit (Markram et al. 2015); Allen V1 model (Billeh et al. 2020).
- Two-compartment pyramidal neurons (soma + apical tuft) are used in theories where top-down and bottom-up inputs combine multiplicatively (Larkum 2013), and in biologically plausible backprop proposals (Guerguiev et al. 2017; Payeur et al. 2021).
