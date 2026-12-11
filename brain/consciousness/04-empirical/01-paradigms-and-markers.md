# Experimental Paradigms and Neural Markers

## 1. Contrastive method (Baars 1988)

Hold the stimulus (nearly) constant, vary awareness, and compare. Any difference is a candidate NCC, or a prerequisite, or a consequence (Aru et al. 2012). The paradigm choice determines which confounds remain.

## 2. Paradigms

| Paradigm | Manipulation | Strength | Confound |
|---|---|---|---|
| **Threshold / near-threshold** | stimulus at ~50% detection | identical physical input on seen/unseen trials | criterion shifts, attention fluctuations |
| **Backward masking** | target followed by mask at SOA ~ 30–100 ms | precise control of visibility | mask interacts with target processing |
| **Metacontrast masking** | non-overlapping mask; U-shaped visibility | matched $d'$ possible (Lau & Passingham 2006) | |
| **Binocular rivalry** | different images to each eye; percept alternates | constant input, changing percept | report required to know percept |
| **Continuous flash suppression (CFS)** | dynamic masks to one eye suppress the other for seconds | long suppression | residual processing debates |
| **Attentional blink** | T2 missed 200–500 ms after T1 | attention-limited access | task load |
| **Inattentional blindness** | unexpected stimulus while attention elsewhere | ecologically valid | memory vs perception failure |
| **Change blindness** | flicker / mudsplash between scenes | shows limits of access | memory vs experience |
| **Sperling partial report** | cued recall of letter arrays | overflow evidence | inference vs experience |
| **Blindsight, neglect, split-brain** | lesion-based dissociations | strong dissociations | rare, heterogeneous patients |
| **No-report paradigms** | infer percept without report (e.g., OKN, pupil, task-irrelevant stimuli) | removes report confound | must validate the inferred percept |
| **Report vs no-report contrasts** | same stimuli, report on/off | isolates report-related activity | |

### No-report details

- **OKN in rivalry** (Frässle et al. 2014): optokinetic nystagmus direction reveals dominant percept; frontal activations seen with report largely vanish without report.
- **Task-irrelevant stimuli** (Pitts et al. 2014; Shafto & Pitts 2015): stimuli consciously seen but irrelevant elicit early posterior negativity (VAN) but no P3b.
- **No-cost report alternatives** (Tsuchiya et al. 2015 review): pupil, eye movements, decoding, post-hoc questioning on catch trials.
- Critique (Block 2019; Phillips & Morales 2020): no-report designs may still involve cognitive access ("no-post-perceptual-cognition" is the real goal).

## 3. Neural markers of conscious content

| Marker | Timing | Location | Linked theory | Status |
|---|---|---|---|---|
| **VAN** (visual awareness negativity) | ~150–300 ms | posterior (occipito-temporal) | RPT, IIT | [supported], survives no-report |
| **P3b** | ~300–600 ms | centro-parietal | GNWT | [contested], often absent without task relevance |
| Late sustained activity / ignition | >250 ms | fronto-parietal | GNWT | [contested] |
| Gamma synchrony (30–100 Hz) | variable | local and long-range | binding, GNWT | [contested], tracks attention/contrast |
| Alpha desynchronization | pre/post stimulus | posterior | gating | prestimulus alpha predicts detection; may reflect criterion not sensitivity (Samaha et al. 2017) |
| Figure-ground modulation | ~100 ms+ | V1–V4 | RPT | [supported] |
| fMRI fronto-parietal seen > unseen | — | dlPFC, IPS | GNWT, HOT | [contested] by no-report |
| fMRI content decoding | — | ventral stream, PFC | all | content decodable in posterior cortex reliably; PFC weaker |
| Temporal generalization of decoders | >300 ms | whole brain | GNWT: stable sustained code | [supported] (King & Dehaene 2014) |

**Temporal generalization method** (King & Dehaene 2014): train a classifier at time $t$, test at $t'$. Diagonal pattern = changing code; square pattern = stable sustained code. Conscious trials show a late square (stable) pattern in several studies.

## 4. Markers of conscious state (level)

| Marker | Conscious | Unconscious |
|---|---|---|
| PCI | > 0.31 | < 0.31 |
| LZ complexity / entropy | high | low (except ketamine, REM) |
| Spectral exponent | flatter | steeper |
| Slow waves / bistability (cortical up–down states) | absent locally | dominant |
| Long-range functional connectivity repertoire (fMRI dynamics) | rich, frequent anti-correlated states | dominated by structure-locked patterns (Demertzi et al. 2019) |
| Fronto-parietal effective connectivity | intact | reduced (propofol: feedback from frontal to parietal reduced; Lee et al. 2009) |
| Posterior hot zone slow-wave activity | low (dreaming) | high (no dreaming) (Siclari et al. 2017) |

## 5. Signal-processing considerations

- **ERP components** are averages; single-trial variability matters (bimodality as evidence for all-or-none).
- **Decoding** shows information present, not that it is used or experienced.
- **Connectivity**: coherence, PLV, wPLI (robust to volume conduction), Granger, DCM (dynamic causal modeling; model-based effective connectivity).
- **Intracranial EEG** gives high spatiotemporal precision but from clinical populations.

## 6. Interpretive principles

1. Separate **detection** from **discrimination** and **confidence**: each can dissociate.
2. Control **criterion**: subjective reports shift with bias; use SDT.
3. Match **performance** when comparing awareness conditions (otherwise you measure capacity).
4. Use **task relevance** manipulations to separate access-related from experience-related activity.
5. Pre-register predictions; prefer adversarial designs (`02-adversarial-collaborations.md`).
