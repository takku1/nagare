# Open brain datasets and benchmarks

Figures marked [V] were checked against the publication on 2026-12-09.

## Connectomes (structure)

| Dataset | Content | Use |
|---|---|---|
| ***C. elegans*** (White et al. 1986; Cook et al. 2019) | 302 neurons, full chemical and gap-junction wiring, both sexes | smallest complete nervous system; whole-animal models |
| **larval *Drosophila*** (Winding et al. 2023) | 3,016 neurons, ~548,000 synapses | complete insect brain at larval stage |
| **FlyWire** (Dorkenwald et al. 2024, *Nature* 634:124–138) [V] | adult female *Drosophila* whole brain: 139,255 neurons, ~54.5 million synapses, cell types and predicted transmitters; codex.flywire.ai | recurrent circuits, motifs, connectome-constrained models |
| **hemibrain** (Scheffer et al. 2020) | ~25,000 neurons, central adult fly brain | central complex, mushroom body |
| **MICrONS** (MICrONS Consortium 2025, *Nature* 640:435–447) [V] | ~1 mm³ mouse visual cortex (V1 and three higher areas): calcium imaging of ~75,000 excitatory neurons (L2–5) during natural movies, then EM reconstruction of the same volume; synapse count roughly half a billion [verify]; microns-explorer.org | structure–function relations, like-to-like wiring |
| **H01** (Shapson-Coe et al. 2024, *Science*) | 1 mm³ human temporal cortex: ~57,000 cells, ~150 million synapses | human cortical microstructure |
| **Allen Mouse Brain Connectivity Atlas** | mesoscale axonal projections from viral tracing | region-to-region wiring with direction |
| **Human Connectome Project** | diffusion and functional MRI, ~1,200 young adults; lifespan and disease extensions | macro connectomes for whole-brain models |

## Activity

| Dataset | Content | Use |
|---|---|---|
| **ZAPBench** (Lueckmann / Immer et al., ICLR 2025) [V] | light-sheet recording of >70,000 neurons across a larval zebrafish brain during nine behavioral conditions; benchmark task: forecast future activity from past activity (Google describes it as predicting the next 30 s); connectome of the same fish under reconstruction | testing dynamical models against real whole-brain activity |
| **IBL Brain-Wide Map** (IBL 2025, *Nature* 645:177–191) [V] | ~621,733 neurons, 699 Neuropixels insertions, 139 mice, 12 labs, 279 brain areas, one standardized decision task | brain-wide representations of decision variables, priors and movement |
| **Allen Brain Observatory** | 2-photon and Neuropixels recordings in mouse visual cortex to standard stimuli | visual coding, model benchmarking |
| **Neural Latents Benchmark** (Pei et al. 2021) | curated spiking datasets (motor, timing, somatosensory) with a held-out neuron prediction task | latent-dynamics model comparison |
| **DANDI Archive** | NWB-format neurophysiology repository | general data source |
| **OpenNeuro** | BIDS-format MRI, EEG, MEG, iEEG | human data source |
| **Natural Scenes Dataset** (Allen et al. 2022) | 7T fMRI, 8 subjects, ~70,000 natural images | vision encoding models |
| **Brain-Score** | benchmarks of models against primate visual and language data | model–brain similarity |

## Cells and genes

| Dataset | Content |
|---|---|
| **Allen Cell Types Database** | morphology, electrophysiology and transcriptomics of mouse and human neurons; downloadable perisomatic biophysical and GLIF models (Teeter et al. 2018) |
| **Allen Brain Cell Atlas / BICCN** | single-cell transcriptomic taxonomies of the whole mouse brain (~5,000 clusters; Yao et al. 2023) and human brain |
| **NeuroMorpho.org** | >200,000 neuron reconstructions |
| **ModelDB** | published computational neuroscience model code |
| **Neuromodulator receptor atlases** (Hansen et al. 2022) | PET maps of 19 receptors and transporters across human cortex |

## Matching datasets to model types

| Model class | Best data to test against |
|---|---|
| single-neuron models | Allen Cell Types electrophysiology |
| network / connectome-constrained models | FlyWire, MICrONS, hemibrain |
| population dynamics / forecasting | ZAPBench, Neural Latents Benchmark, IBL |
| whole-brain models | HCP connectomes plus resting fMRI or MEG |
| coding / encoding models | Allen Brain Observatory, NSD, Brain-Score |
| decision and RL models | IBL behavior and neural data |
