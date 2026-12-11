# Energy, blood flow and brain fluids

## The energy budget [LIT]

- The brain is ~2% of body mass and uses ~20% of resting energy, about 20 W, almost all from glucose oxidation (~120 g glucose per day).
- It has almost no energy reserve: consciousness is lost within ~10 s of interrupted blood flow; neurons begin to die within minutes.
- **Where the energy goes** (Attwell & Laughlin 2001, rodent cortex estimates): most goes to restoring ion gradients after signaling. Synaptic transmission (postsynaptic currents) and action potentials dominate; resting potentials and housekeeping take the rest. Later work revised action-potential costs down for mammalian axons, raising the synaptic share (Harris, Jolivet & Attwell 2012).
- **Consequence: sparse coding.** At these costs, only a small fraction of cortical neurons can be highly active at once (Lennie 2003, ~1% estimate). The brain cannot afford dense codes.

## Efficiency principles

| Principle | Example |
|---|---|
| sparse firing | low mean rates; most information in a few active cells |
| energy-efficient coding | maximize bits per joule rather than bits per second; optimal rates are low (Levy & Baxter 1996; Laughlin 2001) |
| minimal wiring | neurons and areas laid out to shorten wires (wiring economy; Cajal; Chklovskii) |
| small-world topology | short paths with mostly local wiring (`21-large-scale-networks.md`) |
| analog where possible | graded potentials in retina and invertebrates are cheaper per bit at short range |
| myelin | faster and cheaper long-range conduction |

## Neurovascular coupling

Active regions receive more blood within ~1–2 s, peaking ~4–6 s after activity. Astrocytes, pericytes and neurons signal (via NO, prostaglandins, K⁺) to dilate arterioles and capillaries. Blood flow overshoots oxygen use, so active regions have *more* oxygenated blood. This is the **BOLD signal** measured by fMRI (Ogawa et al. 1990; `03-math-models/15-measuring-brain-activity.md`). BOLD tracks local field potentials and synaptic input more closely than spiking output (Logothetis et al. 2001).

## Metabolism

- Glucose enters via GLUT1 (barrier) and GLUT3 (neurons). Astrocytes take up glucose, store glycogen, and may supply lactate to neurons (astrocyte–neuron lactate shuttle) [DEBATED].
- Aerobic glycolysis (glucose use beyond oxygen use) is high in the developing brain and in default-mode regions (Vaishnavi et al. 2010).
- In fasting, ketone bodies can supply a large share of brain energy.

## Blood–brain barrier

Tight junctions between capillary endothelial cells, supported by pericytes and astrocyte endfeet, block most molecules. Lipid-soluble small molecules cross; glucose, amino acids and others use transporters. The barrier protects neurons but keeps most drugs out.

## Cerebrospinal fluid and clearance

- CSF (~150 mL, ~500 mL produced per day) by the choroid plexus; cushions and carries waste.
- **Glymphatic system:** CSF flows into the brain along arteries, mixes with interstitial fluid through astrocytic aquaporin-4 channels, and leaves along veins, faster during sleep (Iliff et al. 2012; Xie et al. 2013) [DEBATED: details of bulk flow vs diffusion]. Meningeal lymphatic vessels drain to lymph nodes (Louveau et al. 2015).

## Modeling notes

- Energy-constrained coding: maximize mutual information minus a cost per spike, $I(S;R)-\lambda\,\mathbb E[\text{cost}]$.
- Hemodynamic models translate neural activity to BOLD: the **Balloon–Windkessel model** (Buxton et al. 1998; Friston et al. 2000), used in DCM and whole-brain models.
- Neural ML analogues: activity regularization (L1 on activations), sparse mixture-of-experts, adaptive computation time.
