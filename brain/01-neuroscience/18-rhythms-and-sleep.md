# Brain rhythms and sleep

## Frequency bands [LIT]

Boundaries vary between labs; functions are associations, not one-to-one mappings.

| Band | Range | Typical contexts | Main generators |
|---|---|---|---|
| infraslow | < 0.1 Hz | resting fluctuations, fMRI network dynamics | neuromodulatory, glial, vascular |
| slow oscillation | ~0.5–1 Hz | slow-wave sleep up/down states | cortex, thalamocortical loops |
| delta | 0.5–4 Hz | deep sleep; also speech phrase tracking | thalamocortical, cortical |
| theta | 4–8 Hz (rodent hippocampus 4–12) | navigation, memory encoding, REM; frontal midline theta in control | medial septum pacing hippocampus |
| alpha | 8–12 Hz | relaxed wakefulness, eyes closed; suppression of unattended inputs ("gating by inhibition", Jensen & Mazaheri 2010) | thalamocortical, pulvinar, deep cortical layers |
| beta | 13–30 Hz | motor maintenance ("status quo"), top-down signals; exaggerated in Parkinson's | cortex–basal ganglia loops, deep layers |
| gamma | 30–100 Hz | local processing, attention, feedforward signaling | PV interneuron–pyramidal loops (PING/ING) |
| high gamma / ripples | 80–250 Hz | broadband high gamma tracks local spiking; hippocampal sharp-wave ripples (~150–250 Hz) for replay | |

## How rhythms are generated

- **E–I loops:** pyramidal cells excite PV interneurons, which inhibit them back; the loop delay sets a gamma period (PING). Interneuron–interneuron networks oscillate alone (ING) (Whittington et al. 2000; Buzsáki & Wang 2012).
- **Pacemakers and intrinsic resonance:** thalamic T-currents, the medial septum for hippocampal theta, h-currents giving theta resonance.
- **Network loops:** thalamocortical loops (spindles, alpha), cortico-basal ganglia loops (beta).
- **Single cells need not oscillate** for a population to oscillate.

## Proposed functions [DEBATED to varying degrees]

- **Communication through coherence:** two areas exchange information effectively when their gamma rhythms are phase-aligned (Fries 2005, 2015).
- **Phase coding:** spike timing relative to an ongoing rhythm carries information (theta phase precession).
- **Multiplexing and cross-frequency coupling:** slow rhythm phase modulates fast rhythm amplitude (theta–gamma), packaging items.
- **Gating by inhibition:** alpha suppresses irrelevant regions.
- **Feedforward vs feedback channels:** gamma for bottom-up, alpha/beta for top-down (Bastos et al. 2015; van Kerkoerle et al. 2014).
- **Consequence, not cause:** synchrony may result from communication rather than enable it (Schneider et al. 2021); rhythms may be epiphenomenal in some cases.

## Measurement caveats [LIT]

- **Aperiodic (1/f) activity:** power spectra have a broadband component whose slope changes with E/I balance and age. Band power can rise because the aperiodic component shifts, without any oscillation. Separate them first (FOOOF/specparam; Donoghue et al. 2020).
- **Bursts, not sustained rhythms:** beta and gamma often occur as brief bursts; trial averages make them look sustained (Lundqvist et al. 2016; Shin et al. 2017).
- **Same band, different mechanisms:** a frequency range does not identify a generator or a function.
- **Non-sinusoidal waveforms:** sharp waveform shapes create spurious harmonics and cross-frequency coupling (Cole & Voytek 2017).

## Sleep

### Architecture
A night has 4–6 cycles of ~90 minutes:
- **NREM N1:** light sleep; theta.
- **NREM N2:** **sleep spindles** (11–16 Hz bursts from the thalamic reticular nucleus) and **K-complexes**.
- **NREM N3 (slow-wave sleep):** large slow oscillations (<1 Hz) and delta; more early in the night.
- **REM:** wake-like EEG (theta, gamma), rapid eye movements, muscle atonia, vivid dreams; more late in the night; high ACh, low NE and serotonin.

### Regulation
Two-process model: homeostatic sleep pressure (S, partly adenosine) plus circadian timing (C, from the SCN) (Borbély 1982). A mutual-inhibition flip-flop between sleep-active VLPO and wake-active monoaminergic nuclei, stabilized by orexin (`11-brainstem-and-hypothalamus.md`).

### What sleep does [LIT, mechanisms DEBATED]
- **Memory consolidation:** coupling of cortical slow oscillations, thalamic spindles and hippocampal ripples during NREM coordinates hippocampal replay with cortical plasticity (active systems consolidation; Diekelmann & Born 2010). Boosting slow oscillations (closed-loop auditory stimulation) improves memory.
- **Synaptic homeostasis hypothesis:** waking learning increases synaptic strength overall; sleep renormalizes it, improving signal-to-noise and saving energy (Tononi & Cirelli 2014) [DEBATED].
- **REM:** emotional memory processing, integration of memories, creative recombination [DEBATED].
- **Waste clearance:** interstitial space expands during sleep, increasing glymphatic clearance of metabolites such as β-amyloid (Xie et al. 2013) [DEBATED in magnitude].
- **Local sleep:** sleep-like slow waves can appear in tired cortical regions of an awake brain (Vyazovskiy et al. 2011).

## Modeling notes

Oscillator models (Stuart–Landau, Kuramoto, PING networks) are in `03-math-models/07-oscillator-models.md`; spectral and phase analysis methods in `03-math-models/15-measuring-brain-activity.md`.
