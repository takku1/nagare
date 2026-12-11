# Thalamus

## What it is

A paired egg-shaped structure (~3 cm long) at the centre of the brain, made of ~50 nuclei. Almost all sensory information (except smell) passes through it on the way to cortex, and every cortical area projects back to it.

## Nuclei by function

| Type | Examples | Input → output |
|---|---|---|
| **first-order (sensory relay)** | LGN (vision), MGN (audition), VPL/VPM (touch) | sensory periphery → primary cortex |
| **motor** | VA/VL | basal ganglia and cerebellum → motor and premotor cortex |
| **higher-order** | pulvinar, mediodorsal (MD), LP | cortex layer 5 → other cortical areas: a cortico-thalamo-cortical route parallel to direct cortical connections (Sherman & Guillery) |
| **limbic** | anterior nuclei | hippocampus (via mammillary bodies) → cingulate cortex |
| **intralaminar / midline** | centromedian, paraventricular | arousal; striatum and diffuse cortex |
| **reticular nucleus (TRN)** | a thin GABAergic shell | receives collaterals of all thalamo-cortical and cortico-thalamic axons; inhibits thalamic relay cells |

## How it works

- **Two firing modes.** Relay cells have T-type Ca²⁺ channels. When depolarized they fire in *tonic* mode (faithful relay); when hyperpolarized, input triggers *burst* mode (a Ca²⁺ spike crowned with Na⁺ spikes), which is a strong "wake-up" signal and the basis of sleep spindles. Neuromodulators (ACh, NE) set the mode.
- **Drivers vs modulators.** Each relay cell gets few "driver" inputs (carry the content) and many "modulator" inputs (cortical layer 6, brainstem) that change gain without changing content (Sherman & Guillery 1998) [LIT].
- **TRN as an attentional gate.** Because TRN inhibits relay cells topographically, prefrontal and basal-ganglia input to TRN can suppress irrelevant channels: the "searchlight" hypothesis (Crick 1984), supported by later work [LIT].
- **Thalamocortical rhythms.** TRN–relay loops generate sleep spindles (11–16 Hz); thalamo-cortical loops pace alpha rhythms and slow oscillations.

## What it computes

Not a passive relay. Current views [LIT, details DEBATED]:
- **Gating and routing:** selects which signals reach cortex and which cortical areas communicate.
- **Context and coordination:** MD thalamus sustains and switches prefrontal task representations (Schmitt et al. 2017).
- **Synchrony between areas:** pulvinar coordinates alpha/gamma coupling between visual areas during attention (Saalmann et al. 2012).
- **State control:** sleep, wake and consciousness depend on thalamocortical integrity; central thalamic stimulation has restored responsiveness in minimally conscious patients.

## Modeling notes

- Thalamic relay cells: integrate-and-fire-or-burst models (Smith et al. 2000) or HH models with T-currents.
- Thalamocortical neural-mass models reproduce alpha, spindles and seizure-like spike-wave dynamics (Robinson's corticothalamic field theory).
- In ML terms, TRN gating resembles multiplicative routing or attention masks over channels; MD–PFC interactions resemble a context controller that switches cortical subnetworks.
