# Brainstem and hypothalamus

## Brainstem

Midbrain, pons and medulla connect the brain to the spinal cord and keep the body alive.

| Structure | Function |
|---|---|
| **medulla** | breathing rhythm (pre-Bötzinger complex), heart rate, blood pressure, swallowing, vomiting |
| **pons** | relays cortex → cerebellum; breathing modulation; REM sleep generation |
| **midbrain tectum** | superior colliculus (orienting, eye movements, multisensory maps), inferior colliculus (auditory relay) |
| **periaqueductal grey (PAG)** | defensive behaviors (freeze, flight), pain modulation via descending opioid pathways |
| **reticular formation** | a diffuse core regulating arousal: the ascending reticular activating system (Moruzzi & Magoun 1949) |
| **cranial nerve nuclei** | sensation and motor control of face, head, throat; vagus nerve to the viscera |

### Neuromodulatory nuclei

Small brainstem and forebrain nuclei broadcast to the whole brain (details in `04-neurotransmitters-and-receptors.md`):

| Nucleus | Modulator | Projects to |
|---|---|---|
| locus coeruleus | noradrenaline | almost everything |
| raphe nuclei | serotonin | almost everything |
| VTA, SNc | dopamine | striatum, prefrontal cortex, limbic areas |
| PPT/LDT, basal forebrain | acetylcholine | thalamus, cortex, hippocampus |
| tuberomammillary nucleus | histamine | cortex |

Together these nuclei set **brain state**: asleep or awake, calm or alert, exploring or exploiting.

## Hypothalamus

About 4 g of tissue below the thalamus that keeps the body's internal variables near set points and drives motivated behavior.

| Nucleus / area | Function |
|---|---|
| **suprachiasmatic nucleus (SCN)** | master circadian clock (~24 h transcriptional feedback loop; entrained by light via the retina) |
| **arcuate nucleus** | hunger and satiety: AgRP/NPY neurons (hunger) vs POMC neurons (satiety); read leptin, ghrelin, insulin |
| **paraventricular nucleus (PVN)** | stress (CRH → HPA axis → cortisol), oxytocin, vasopressin |
| **ventrolateral preoptic (VLPO)** | sleep-promoting GABAergic neurons |
| **lateral hypothalamus** | orexin (wakefulness), feeding, reward |
| **preoptic area** | temperature regulation, parental and sexual behavior |
| **ventromedial hypothalamus** | defensive aggression, glucose regulation |
| **supraoptic / PVN magnocellular** | water balance (vasopressin), birth and bonding (oxytocin) |

### How homeostatic control works

The hypothalamus implements negative feedback with **allostasis**: it senses internal variables (temperature, glucose, osmolality, hormones), compares them with set points that themselves shift with context and anticipation, and drives corrections through three outputs:

1. **Autonomic** (sympathetic "fight or flight", parasympathetic "rest and digest");
2. **Endocrine** (pituitary hormones: cortisol, thyroid, growth, reproductive hormones);
3. **Behavioral** (hunger, thirst, warmth-seeking, sleep pressure) by modulating the reward and action systems.

### Sleep–wake switch

A flip-flop: sleep-promoting VLPO neurons and wake-promoting monoaminergic nuclei inhibit each other, giving rapid, stable transitions; orexin stabilizes the wake side (Saper et al. 2001). Sleep timing combines a **homeostatic process S** (pressure rising with time awake, partly adenosine) and a **circadian process C** (the SCN clock) (Borbély 1982).

## Modeling notes

- Breathing: central pattern generator models (`03-math-models/07-oscillator-models.md`).
- Circadian clock: transcription–translation feedback oscillators (Goldbeter model).
- Homeostasis: set-point control, integral feedback; reinforcement learning with internal states (homeostatic RL: reward = reduction in drive; Keramati & Gutkin 2014).
- Sleep: the two-process model; flip-flop mutual-inhibition models (Phillips–Robinson).
