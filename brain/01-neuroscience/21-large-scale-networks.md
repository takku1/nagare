# Large-scale networks and the connectome

## Connectomes at different scales

| Scale | Method | Examples |
|---|---|---|
| **micro** (synapse by synapse) | serial-section electron microscopy | *C. elegans*: 302 neurons, ~7,000 synapses (White et al. 1986); larval *Drosophila* 3,016 neurons (Winding et al. 2023); adult *Drosophila* whole brain FlyWire: 139,255 neurons, 54.5 million synapses (Dorkenwald et al. 2024) [V]; mouse visual cortex cubic millimetre MICrONS (2025) [V]; human cortex cubic millimetre H01 (Shapson-Coe et al. 2024) |
| **meso** (cell types and projections) | viral tracing | Allen Mouse Brain Connectivity Atlas; macaque tract-tracing (Markov et al.) |
| **macro** (regions and tracts) | diffusion MRI tractography | Human Connectome Project; ~100–1,000 regions |

## Organizing principles [LIT] (Bullmore & Sporns 2009; Sporns 2011)

- **Small world:** high local clustering with short global path length.
- **Modularity:** densely connected communities (visual, somatomotor, etc.) with sparser links between them.
- **Hubs and the rich club:** a few highly connected regions (precuneus, superior frontal, superior parietal, insula) are densely interconnected with each other, forming a backbone for integration (van den Heuvel & Sporns 2011). Hubs are costly and vulnerable in disease.
- **Wiring cost vs efficiency:** networks are cheap (mostly short connections) but not minimal; the long connections they keep support integration.
- **Exponential distance rule:** connection probability falls exponentially with distance (Ercsey-Ravasz et al. 2013).
- **Heavy-tailed weights:** connection strengths span orders of magnitude (log-normal).

## Functional networks

Correlations in spontaneous fMRI activity reveal reproducible resting-state networks (Biswal et al. 1995; Yeo et al. 2011, 7 and 17 network parcellations):

| Network | Core regions | Associated with |
|---|---|---|
| **visual** | occipital | vision |
| **somatomotor** | pre/postcentral | movement, touch |
| **dorsal attention** | intraparietal sulcus, frontal eye fields | goal-directed attention |
| **ventral attention / salience** | anterior insula, dorsal ACC | detecting relevant events; switching between networks |
| **frontoparietal control** | DLPFC, posterior parietal | flexible cognitive control; reconfigures across tasks |
| **default mode (DMN)** | medial PFC, posterior cingulate/precuneus, angular gyrus, medial temporal | self-referential thought, memory, imagining the future, social cognition; deactivates in many external tasks (Raichle et al. 2001) |
| **limbic** | orbitofrontal, temporal pole | value, emotion |

**Principal gradient:** a single axis of cortical organization runs from primary sensory/motor areas to the default mode network, ordering areas by abstraction and timescale (Margulies et al. 2016).

## Dynamics on the network

- Functional connectivity is constrained by structure but not identical to it; it fluctuates over seconds to minutes (dynamic FC).
- **Metastability:** the brain visits many partially synchronized states without settling, which models link to operating near a critical point (Deco & Kringelbach; Tognoli & Kelso 2014).
- **Structural eigenmodes:** patterns of activity can be expressed as combinations of eigenvectors of the connectome Laplacian, "connectome harmonics" (Atasoy et al. 2016) [V]. A 2023 study argued that geometric eigenmodes of the cortical surface explain fMRI activity better than connectome-based ones (Pang et al. 2023, *Nature*) [DEBATED].
- **Communication models:** how signals actually travel (shortest paths, diffusion, navigation) is an open question (Avena-Koenigsberger, Misic & Sporns 2018).

## Network neuroscience of disease

Lesions to hubs cause wider deficits; Alzheimer's spreads along connected networks (network degeneration hypothesis; Seeley et al. 2009); schizophrenia and autism show altered integration and segregation [LIT, effect sizes DEBATED].

## Modeling notes

Graph theory measures (degree, clustering, path length, modularity, participation coefficient); Laplacian eigenmodes; whole-brain models that place neural masses or Stuart–Landau oscillators on connectome nodes (`03-math-models/10-whole-brain-models.md`).
