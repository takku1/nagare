# brain/: how the brain works, and how it is modeled mathematically

A research knowledge base on neuroscience and the mathematics of brain activity. It began from the starting note (`general, starting point - to be deleted.md`), which audited the UCA rev15 fabric against biology. The note has since grown into a general reference, so the main sections stand on their own and do not depend on rev15.

The starting note can be deleted once you have reviewed this set. Everything in it is carried here with sources, or corrected in `00-audit/03-source-review.md`.

## Layout

```
brain/
├── README.md                    this file
├── sources.md                   bibliography with verification status
├── UNDERLYING-ANALYSIS.md       the one problem under all of brain/: bounded present, 5 math cores, one machine
├── SYNTHESIS.md               verdicts on the Held Present claims (H1–H5, P1–P6, HP-D P1–P5)
├── SPECS.md                   index of the 13 proposed AI specs and their smoke tests
├── ROADMAP.md                   checklist for the remaining disciplines (psychology, Gestalt, neuropsychology, ...)
├── 01-neuroscience/             how the brain works: 22 topic files + README
│   ├── 01-04  parts             neurons, glia, synapses, transmitters and receptors
│   ├── 05     layout            anatomy overview and the main loops
│   ├── 06-16  systems           cortex, thalamus, basal ganglia, hippocampus, cerebellum,
│   │                            brainstem and hypothalamus, emotion, senses, movement,
│   │                            attention and executive function, language
│   └── 17-22  whole brain       plasticity, rhythms and sleep, development, energy,
│                                large-scale networks, theories of brain function
├── 03-math-models/              mathematical models: 16 files + README
│   ├── 01-03  cells             neuron, dendrite and synapse models
│   ├── 04     learning rules    Hebb, BCM, STDP, three-factor, homeostatic, structural
│   ├── 05-10  dynamics          networks, neural mass, oscillators, fields, attractors, whole brain
│   ├── 11-14  computation       reinforcement learning, Bayesian/predictive/decision, coding, criticality
│   └── 15-16  practice          measuring and analysing activity; brain-inspired ML
├── 04-reference/                datasets, timescales, glossary
├── 02-model-families/           the same model families, annotated against the UCA fabric
├── 00-audit/                    the rev15 bridge: thesis, scorecard, review of the starting note
└── traditional-ai/              all of the above recast as mainstream ML (transformers, SSMs, RL, LLMs):
                                 primer, core translation, one file per discipline, the Held Present
                                 Transformer design + PyTorch reference, benchmark and lesion map
```

## Reading paths

| Goal | Path |
|---|---|
| a general picture of the brain | `01-neuroscience/README.md`, then 05 (anatomy), 06–11 (systems) |
| the math of brain activity | `03-math-models/README.md` (ladder of abstraction), then 01, 05–07, 09, 10 |
| how the brain learns | `01-neuroscience/17`, `03-math-models/04` and `11` |
| rhythms and brain waves | `01-neuroscience/18`, `03-math-models/07` and `15` |
| memory | `01-neuroscience/09` and `15`, `03-math-models/09` |
| real data to test models against | `04-reference/datasets.md` |
| connecting all this back to the UCA fabric | `00-audit/README.md` |
| what all this looks like as conventional AI (transformers, SSMs, LLMs) | `traditional-ai/README.md` |

## Conventions

- **Labels:** [LIT] textbook or review consensus · [DEBATED] active controversy · [V]/[K]/[!] source verification status (see `sources.md`).
- **Paths** inside files are relative to `brain/`.
- **Numbers** are adult human, order-of-magnitude reference values unless stated.
- Neuroscience files end with **Modeling notes** pointing to the relevant math-model file; math-model files give equations, behaviors, uses and limits.

## Not yet written

The rev15-specific mechanism files, extended-state architecture, biological-function benchmarks and experiment backlog planned in the first pass. `00-audit/README.md` lists them and the background files each would draw on.
