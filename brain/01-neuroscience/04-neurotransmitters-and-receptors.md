# Neurotransmitters and receptors

## What it is

Chemical signals come in three functional classes, distinguished by speed and reach:

| Class | Examples | Receptor type | Speed | Reach |
|---|---|---|---|---|
| **fast transmitters** | glutamate (excitatory), GABA and glycine (inhibitory) | mostly ionotropic | ~1–10 ms | one synapse |
| **neuromodulators** | dopamine, noradrenaline (norepinephrine), serotonin, acetylcholine, histamine, adenosine | mostly metabotropic (GPCR) | ~100 ms – minutes | volume transmission: many cells, whole regions |
| **neuropeptides** | oxytocin, vasopressin, orexin (hypocretin), endorphins/enkephalins, substance P, NPY, CRH | GPCR | seconds – hours | diffuse; co-released with transmitters during high-frequency firing |

Plus unconventional messengers: **endocannabinoids** (retrograde, post → pre), **nitric oxide** (diffusible gas), and hormones from the body (cortisol, estrogen, insulin, leptin, ghrelin) that act on brain receptors.

**The key principle: the receptor, not the molecule, decides the effect.** Dopamine excites through D1-type receptors (raise cAMP) and inhibits through D2-type (lower cAMP). The same modulator can have opposite effects on two neighboring cells, and dose-response curves are often inverted-U shaped (too little and too much both impair, e.g. dopamine in prefrontal working memory) [LIT].

## Fast transmitters

| Transmitter | Main receptors | Role |
|---|---|---|
| **glutamate** | AMPA (fast excitation), NMDA (coincidence detection, plasticity), kainate, mGluR1–8 (metabotropic) | ~80–90% of synapses; all long-range cortical communication |
| **GABA** | GABA-A (fast Cl⁻ inhibition; target of benzodiazepines, barbiturates, alcohol), GABA-B (slow K⁺ inhibition) | inhibition, timing, gain control, rhythms |
| **glycine** | glycine receptor | inhibition in spinal cord and brainstem; NMDA co-agonist |

## Neuromodulatory systems

Each comes from a small set of nuclei and projects widely.

| Modulator | Source nuclei | Receptors | Established functions [LIT] |
|---|---|---|---|
| **dopamine** | VTA, substantia nigra pars compacta, hypothalamus | D1, D5 (excitatory, Gs); D2, D3, D4 (inhibitory, Gi) | reward prediction error and reinforcement learning (Schultz, Dayan & Montague 1997); motivation and vigor; movement initiation (lost in Parkinson's); working-memory stability in PFC |
| **noradrenaline** | locus coeruleus (~50,000 neurons in humans, projecting to nearly the whole brain) | α1, α2, β1–3 | arousal, vigilance, network gain, response to unexpected uncertainty; adaptive gain theory: tonic vs phasic LC modes trade exploration against exploitation (Aston-Jones & Cohen 2005) |
| **serotonin** | raphe nuclei | 14+ receptor subtypes (5-HT1–7) | mood, patience and waiting for delayed reward, behavioral inhibition, flexibility; the least settled computationally [DEBATED] |
| **acetylcholine** | basal forebrain (nucleus basalis, medial septum), brainstem (PPT/LDT), striatal interneurons | nicotinic (ionotropic), muscarinic M1–M5 | attention, sensory gain, encoding vs retrieval mode in hippocampus, expected uncertainty (Yu & Dayan 2005); REM sleep |
| **histamine** | tuberomammillary nucleus | H1–H4 | wakefulness (antihistamines cause drowsiness) |
| **adenosine** | released from ATP breakdown by neurons and astrocytes | A1 (inhibitory), A2A | sleep pressure accumulates with waking; caffeine blocks adenosine receptors |
| **orexin** | lateral hypothalamus | OX1, OX2 | stabilizes wakefulness; its loss causes narcolepsy |

## A computational theory of neuromodulation

Doya (2002) proposed that the four main modulators set the **meta-parameters of learning** [V]:

| Modulator | Meta-parameter |
|---|---|
| dopamine | reward prediction error δ (the teaching signal) |
| serotonin | discount factor γ (time horizon of reward prediction) |
| noradrenaline | inverse temperature β (randomness of action selection) |
| acetylcholine | learning rate α (speed of memory update) |

It is a useful framework and partly supported (dopamine strongly, the others partially). Real systems interact and each has several roles.

Related frameworks: uncertainty (ACh = expected, NE = unexpected uncertainty; Yu & Dayan 2005), gain control (modulators change the slope of neural input–output curves and so reshape whole-network dynamics; Shine et al. 2021) [V].

## How drugs act (examples)

| Drug | Target | Effect |
|---|---|---|
| benzodiazepines | GABA-A positive modulator | enhanced inhibition, anxiolysis |
| SSRIs (fluoxetine etc.) | serotonin reuptake transporter | raised serotonin tone over weeks |
| L-DOPA | dopamine precursor | restores dopamine in Parkinson's |
| antipsychotics | D2 antagonists | reduce dopamine signaling |
| beta blockers | β-adrenergic antagonists | blunt noradrenaline/adrenaline effects (peripheral and central); nothing to do with beta-band rhythms |
| ketamine | NMDA antagonist | dissociation; rapid antidepressant effect |
| caffeine | adenosine receptor antagonist | wakefulness |
| nicotine | nicotinic ACh agonist | attention, arousal |
| opioids | μ-opioid receptor agonists | analgesia, reward |
| psychedelics (psilocybin, LSD) | 5-HT2A agonists | altered perception; flattened hierarchical processing hypotheses [DEBATED] |

## Modeling notes

Neuromodulation is usually modeled as a slow change in parameters, not as a signal in the network: a gain $g$ on the transfer function $r=f(gI)$, a shift in threshold, a change in learning rate, or a multiplicative factor in a plasticity rule (`03-math-models/04-plasticity-rules.md`). A receptor-specific version: unit $i$'s parameter $\theta_i=\theta_i^0+\sum_kR_{ik}m_k$, where $m_k$ is modulator concentration and $R_{ik}$ the receptor sensitivity. Blocking a receptor sets a column of $R$ to zero without removing the signal.
