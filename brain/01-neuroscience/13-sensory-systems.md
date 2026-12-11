# Sensory systems

## Common principles [LIT]

1. **Transduction:** specialized receptors turn energy into membrane potentials (photoreceptors, hair cells, mechanoreceptors, chemoreceptors).
2. **Adaptation:** receptors and circuits respond to change, not to constant input; gain adjusts to the input's statistics.
3. **Receptive fields:** each neuron responds to a region of the sensory space with a characteristic pattern (center–surround, orientation, frequency band).
4. **Lateral inhibition:** neighbors suppress each other, sharpening contrast.
5. **Topographic maps:** neighboring receptors map to neighboring neurons.
6. **Parallel pathways and hierarchy:** separate channels for different features, combined across stages with growing receptive fields and invariance.
7. **Efficient coding:** early sensory codes reduce redundancy given natural input statistics (Barlow 1961; `03-math-models/13-neural-coding.md`).
8. **Top-down influence:** expectation, attention and context reshape responses from the earliest cortical stage.

## Vision

- **Retina:** ~120 million rods (dim light), ~6 million cones (color: S, M, L), processed by bipolar, horizontal and amacrine cells into ~1 million retinal ganglion cell axons (the optic nerve), a ~100:1 compression. About 20–40 ganglion cell types send parallel "movies" (ON/OFF, transient/sustained, direction-selective).
- **Pathway:** retina → LGN (thalamus) → V1 → hierarchy. Also retina → superior colliculus (orienting) and → SCN (circadian).
- **V1:** orientation selectivity, simple and complex cells (Hubel & Wiesel 1959–62), ocular dominance columns, Gabor-like receptive fields that sparse coding of natural images reproduces (Olshausen & Field 1996).
- **Two streams:** ventral (V4 → inferotemporal cortex: object and face identity; face patches) and dorsal (MT for motion → parietal: space and action).
- **Deep networks** trained on object recognition predict ventral-stream responses better than earlier models (Yamins et al. 2014) [LIT].

## Audition

- Cochlea performs a mechanical frequency analysis: the basilar membrane is tonotopic; ~3,500 inner hair cells send the signal, outer hair cells amplify actively.
- Brainstem nuclei compute sound location from interaural time differences (µs precision, coincidence detection) and level differences.
- Inferior colliculus → MGN → auditory cortex (tonotopic; hierarchy toward speech and music areas).

## Somatosensation

- Mechanoreceptors (Meissner, Merkel, Pacinian, Ruffini) for touch and vibration; proprioceptors (muscle spindles, Golgi tendon organs) for body position; thermoreceptors; nociceptors for pain.
- Dorsal column → medial lemniscus → VPL thalamus → S1 (somatotopic homunculus). Pain and temperature take the spinothalamic tract.
- Pain is heavily modulated: gate control in the spinal cord (Melzack & Wall 1965), descending opioid control from PAG, and expectation (placebo).

## Smell and taste

- **Olfaction:** ~400 receptor types in humans; each olfactory neuron expresses one; all neurons with the same receptor converge on one or two glomeruli in the olfactory bulb. The bulb projects directly to piriform cortex and amygdala without a thalamic relay. Piriform coding resembles a random expansion (like cerebellar granule cells and the fly mushroom body).
- **Taste:** five basic qualities (sweet, salty, sour, bitter, umami) via receptor cells → brainstem → thalamus → insula. Flavor mostly comes from smell.

## Interoception and the vestibular system

- Interoceptive afferents (vagus, spinal) report heart, lungs, gut and immune state to the brainstem and insula.
- Vestibular organs (semicircular canals for rotation, otoliths for linear acceleration and gravity) drive balance and gaze stabilization, and feed head-direction cells.

## Multisensory integration

Superior colliculus and association cortex combine senses. Humans weight cues by their reliability, close to the Bayes-optimal rule (Ernst & Banks 2002):
$$\hat s=\frac{\sigma_2^2}{\sigma_1^2+\sigma_2^2}s_1+\frac{\sigma_1^2}{\sigma_1^2+\sigma_2^2}s_2.$$

## Modeling notes

Linear–nonlinear–Poisson models and generalized linear models for receptive fields; divisive normalization as a canonical computation (Carandini & Heeger 2012); efficient and sparse coding; deep convolutional networks as models of the ventral stream; Bayesian cue combination.
