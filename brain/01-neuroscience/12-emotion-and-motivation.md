# Emotion and motivation

## Structures

| Structure | Role |
|---|---|
| **amygdala** (basolateral, central nuclei) | learns what predicts threat and reward; fear conditioning; tags memories with emotional significance; drives autonomic and defensive responses via the central nucleus → hypothalamus, PAG |
| **nucleus accumbens / ventral striatum** | value and motivation; "wanting"; integrates dopamine RPE with limbic input |
| **ventral tegmental area** | dopamine to accumbens and prefrontal cortex |
| **orbitofrontal cortex (OFC)** | current value of outcomes; flexible updating when values change (devaluation, reversal); cognitive map of task state (Wilson et al. 2014) |
| **ventromedial PFC** | integrates value for decisions; emotion regulation; damage (Phineas Gage, Damasio's patients) impairs real-world decisions while IQ stays intact |
| **anterior cingulate cortex (ACC)** | conflict and error monitoring; cost–benefit of effort; pain affect |
| **insula** | interoception (awareness of body states: heartbeat, breath, gut), disgust, emotional awareness |
| **hypothalamus, PAG** | the execution of drives and defensive behaviors (`11-brainstem-and-hypothalamus.md`) |
| **bed nucleus of the stria terminalis** | sustained anxiety (vs phasic fear in amygdala) |

## How fear learning works (the best-understood case)

Pavlovian fear conditioning: a tone (CS) paired with a shock (US). CS and US inputs converge on lateral amygdala neurons; Hebbian, NMDA-dependent LTP strengthens CS synapses; the central nucleus then drives freezing, heart rate and stress hormones. **Extinction** is new inhibitory learning (involving ventromedial PFC and intercalated cells), not erasure, which is why fear can return (LeDoux 2000; Maren & Quirk 2004) [LIT].

## Theories of emotion

| Theory | Core claim |
|---|---|
| James–Lange (1880s) | emotion is the perception of bodily changes |
| Cannon–Bard (1920s) | bodily response and feeling arise in parallel from the thalamus |
| appraisal theories | emotions follow from evaluations of events relative to goals |
| basic emotions (Ekman; Panksepp) | a small set of evolved circuits (fear, rage, seeking, care, panic/grief, play, lust) |
| constructed emotion (Barrett 2017) | emotions are predictions that categorize interoceptive signals in context; no dedicated circuits per emotion [DEBATED] |
| somatic marker hypothesis (Damasio) | bodily signals bias decisions under uncertainty |

## Motivation

- **Wanting vs liking:** dopamine drives incentive salience ("wanting") rather than hedonic pleasure ("liking"), which uses opioid and endocannabinoid hotspots in accumbens and pallidum (Berridge & Robinson) [LIT].
- **Effort and opportunity cost:** tonic dopamine reports average reward rate, setting how vigorously to act (Niv et al. 2007).
- **Homeostatic drives** (hunger, thirst, temperature) increase the value of the relevant rewards: the same food is worth more when hungry.
- **Curiosity and information seeking:** dopamine neurons respond to information about upcoming rewards; intrinsic motivation models reward learning progress or novelty (Gottlieb & Oudeyer 2018).

## Modeling notes

- Rescorla–Wagner and TD learning for Pavlovian conditioning; extinction as context-specific learning (latent-cause models; Gershman et al. 2010).
- Homeostatic reinforcement learning (Keramati & Gutkin 2014): reward = reduction in distance from set point.
- Active-inference and interoceptive-inference accounts of emotion (Seth 2013).
- Intrinsic-motivation RL (curiosity, empowerment, learning progress).
