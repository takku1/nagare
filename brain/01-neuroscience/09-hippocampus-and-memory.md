# Hippocampus and memory systems

## Memory systems [LIT] (Squire 2004)

| System | Content | Main structures |
|---|---|---|
| **declarative / explicit** | episodic (events: what, where, when) and semantic (facts) | hippocampus, medial temporal lobe, neocortex |
| **procedural** | skills and habits | basal ganglia, cerebellum, motor cortex |
| **priming / perceptual learning** | faster processing of repeated stimuli | sensory cortex |
| **classical conditioning** | emotional (amygdala), motor reflexes (cerebellum) | |
| **working memory** | seconds-long active holding | prefrontal and parietal cortex (`15-attention-and-executive-function.md`) |

Patient H.M. (bilateral medial temporal removal, 1953) lost the ability to form new declarative memories while keeping skills, working memory and old memories, which separated these systems.

## Hippocampal anatomy

The trisynaptic circuit:

```
Entorhinal cortex (EC, layer II) ──perforant path──► Dentate gyrus (DG)
DG ──mossy fibres──► CA3 (strong recurrent collaterals)
CA3 ──Schaffer collaterals──► CA1 ──► subiculum ──► EC (layer V) ──► neocortex
EC layer III ──────────────────────► CA1 (direct path)
```

| Region | Proposed computation |
|---|---|
| **DG** | pattern separation: sparse coding (~2% active) makes similar inputs distinct; one of few sites of adult neurogenesis (in rodents; in adult humans [DEBATED]) |
| **CA3** | pattern completion: recurrent collaterals act as an autoassociative attractor memory, retrieving a full memory from a partial cue (Marr 1971; Treves & Rolls 1994) |
| **CA1** | compares CA3 recall with direct EC input (novelty / mismatch); output |

## Spatial cells

| Cell | Fires when | Found in |
|---|---|---|
| **place cells** | the animal is at one location (O'Keefe & Dostrovsky 1971) | CA1, CA3 |
| **grid cells** | at the vertices of a triangular lattice tiling space; modules at different scales (Hafting et al. 2005) | medial EC |
| **head-direction cells** | the head points one way | many regions; ring attractor (`03-math-models/09-attractor-networks.md`) |
| **border / boundary, object-vector, speed cells** | near walls, near objects, at a speed | EC, subiculum |
| **time cells** | at a moment within a delay | CA1 |
| **concept cells** | a specific person or concept, in any modality ("Jennifer Aniston neuron"; Quiroga et al. 2005) | human MTL |

Grid cells perform path integration: they update position from self-motion using continuous-attractor dynamics. The same map-like codes are used for non-spatial relations (social, conceptual), supporting the idea of a general **cognitive map** (Tolman 1948; Behrens et al. 2018; Whittington et al. 2020, the Tolman-Eichenbaum Machine).

## Rhythms and replay

- **Theta (4–12 Hz in rodents)** during exploration. Place cells fire at progressively earlier theta phases as the animal crosses a field (**phase precession**, O'Keefe & Recce 1993), compressing sequences into ~100 ms cycles.
- **Theta–gamma coding:** several items held in gamma sub-cycles nested within a theta cycle (Lisman & Jensen 2013) [LIT; DEBATED as a general WM code].
- **Sharp-wave ripples (~150–250 Hz)** during rest and slow-wave sleep. Place-cell sequences **replay** in compressed form (forward and reverse); disrupting ripples impairs memory (Girardeau et al. 2009). Replay is proposed to drive consolidation and planning.

## Consolidation

- **Standard model:** the hippocampus first binds cortical traces, then over days to years replay trains the cortex until memories become hippocampus-independent.
- **Complementary learning systems** (McClelland, McNaughton & O'Reilly 1995): a fast-learning hippocampus with sparse, separated codes plus a slow-learning neocortex with overlapping distributed codes. Interleaved replay lets cortex learn without catastrophic interference [LIT].
- **Multiple trace / trace transformation theory:** vivid episodic detail always needs the hippocampus; only gist becomes cortical (Nadel & Moscovitch 1997) [DEBATED].
- **Reconsolidation:** retrieved memories become labile and are re-stored, so recall can modify them.

## Modeling notes

Hopfield attractors (CA3), sparse expansion coding (DG), continuous attractors (grid and HD cells), successor representations (place fields as predictive maps; Stachenfeld et al. 2017), CLS models for consolidation, and generative replay in continual-learning ML (van de Ven et al. 2020).
