# Anatomy overview

## Divisions of the nervous system

```
Nervous system
├── Central (CNS)
│   ├── Brain
│   │   ├── Forebrain (prosencephalon)
│   │   │   ├── Telencephalon: cerebral cortex, basal ganglia, hippocampus, amygdala, olfactory bulb
│   │   │   └── Diencephalon: thalamus, hypothalamus, epithalamus (pineal)
│   │   ├── Midbrain (mesencephalon): superior/inferior colliculi, substantia nigra, VTA, periaqueductal grey
│   │   └── Hindbrain (rhombencephalon): pons, medulla, cerebellum
│   └── Spinal cord
└── Peripheral (PNS)
    ├── Somatic: sensory afferents, motor efferents
    └── Autonomic: sympathetic, parasympathetic, enteric (~500 million neurons in the gut)
```

## Grey and white matter

- **Grey matter:** cell bodies, dendrites, synapses. Cortex (outer sheet), nuclei (clusters deep in the brain).
- **White matter:** myelinated axons connecting regions. Major tracts: corpus callosum (~200 million axons between hemispheres), internal capsule (cortex ↔ thalamus, brainstem, spinal cord), arcuate fasciculus (language areas), cingulum, uncinate fasciculus. White matter is ~40–50% of brain volume.

## Cerebral cortex by lobe

| Lobe | Major functions |
|---|---|
| frontal | motor control, planning, working memory, decision-making, speech production (Broca's area, left) |
| parietal | somatosensation, spatial attention, numbers, sensorimotor integration |
| temporal | audition, language comprehension (Wernicke's area, left), object recognition, memory (medial temporal lobe) |
| occipital | vision |
| insula | interoception, taste, emotional awareness |
| cingulate / limbic | emotion, error monitoring, motivation |

These are coarse labels; most functions use distributed networks (`21-large-scale-networks.md`).

## Five recurrent loops that organize the brain

1. **Cortico-thalamo-cortical:** every cortical area exchanges signals with a thalamic nucleus. Underlies sensory relay, attention and the rhythms of sleep and wake.
2. **Cortico-basal ganglia-thalamo-cortical:** parallel loops (motor, oculomotor, associative, limbic) that select actions and thoughts and learn from dopamine.
3. **Cortico-cerebellar:** cortex → pons → cerebellum → thalamus → cortex; prediction and fine timing.
4. **Hippocampal-cortical:** entorhinal cortex ↔ hippocampus ↔ neocortex; episodic memory and consolidation.
5. **Ascending modulatory:** brainstem and basal forebrain nuclei broadcast to cortex and receive descending control from prefrontal cortex.

## Hierarchy and laterality

- **Hierarchy:** sensory input enters primary areas and flows "up" to association areas through feedforward connections (from superficial layers), with feedback connections (from deep layers) flowing back down. Feedback outnumbers feedforward in many pathways [LIT] (Felleman & Van Essen 1991; Markov et al. 2014).
- **Laterality:** each hemisphere controls and senses the opposite side of the body. Language is left-lateralized in ~95% of right-handers; some spatial attention and face processing are right-biased. The popular "left logical / right creative" split is not supported.

## Ventricles, blood supply, protection

- Cerebrospinal fluid (~150 mL, renewed ~3–4 times a day) cushions the brain and clears waste.
- Blood supply from the internal carotid and vertebral arteries, joined in the circle of Willis. Neurons die within minutes without oxygen.
- Blood–brain barrier: tight-junctioned endothelium controls what enters (`20-energy-and-blood-flow.md`).

## Modeling notes

Anatomy enters models as **structure**: which populations connect, with what delays (distance / conduction speed) and what strengths. Whole-brain models take a structural connectome from diffusion MRI as their coupling matrix (`03-math-models/10-whole-brain-models.md`).
