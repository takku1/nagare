# Attention and executive function

## Prefrontal cortex (PFC)

The front third of the cortex, greatly expanded in primates. Subregions: dorsolateral (DLPFC: working memory, rules), ventrolateral (inhibition, retrieval), orbitofrontal and ventromedial (value), anterior cingulate (conflict, effort), frontopolar (exploration, branching between goals). It matures last, into the mid-20s.

## Working memory

Holding and manipulating information over seconds. Capacity is limited to roughly 4 items (Cowan 2001), more accurately a limited resource shared across items, with precision falling as load rises (Ma, Husain & Bays 2014) [LIT].

Mechanisms [DEBATED]:

| Hypothesis | Evidence |
|---|---|
| **persistent activity** in PFC neurons during delays (Fuster 1971; Goldman-Rakic) held by recurrent attractor dynamics | classic delay-period recordings; bump-attractor models of spatial WM (Compte et al. 2000) |
| **activity-silent** storage in short-term synaptic facilitation, reactivated when needed (Mongillo et al. 2008; Stokes 2015) | items decodable after a "ping" despite silent delays (Wolff et al. 2017) |
| **bursty dynamics**: brief gamma bursts carry content, beta bursts gate it out (Lundqvist et al. 2016) | trial-level burst analysis in monkeys |
| **dynamic coding**: the representing population changes across the delay while a stable subspace persists | population decoding studies |

The models are not mutually exclusive: persistent activity for actively attended items, synaptic traces for the rest is a common synthesis.

**Gating.** Working memory needs to update on relevant input and protect against distractors. In PBWM (O'Reilly & Frank 2006), basal ganglia "Go" signals open the gate into PFC stripes; dopamine trains when to gate. Thalamus (MD) supports maintenance and switching.

## Cognitive control

- **Inhibition:** stopping a prepotent response (stop-signal task, right inferior frontal gyrus → STN hyperdirect pathway).
- **Shifting:** switching tasks or rules (Wisconsin Card Sorting; switch costs).
- **Updating:** replacing WM contents.
- **Conflict monitoring:** ACC detects conflict (e.g. Stroop) and increases control (Botvinick et al. 2001).
- **Expected value of control:** control is costly, so the brain allocates it where the payoff justifies the cost (Shenhav, Botvinick & Cohen 2013).
- **Mixed selectivity:** PFC neurons respond to nonlinear combinations of task variables, giving high-dimensional representations that let a linear readout implement many rules (Rigotti et al. 2013) [LIT].
- **Hierarchical control:** more anterior PFC handles more abstract or temporally extended goals (Koechlin; Badre).

## Attention

| Kind | Description | Circuit |
|---|---|---|
| **bottom-up (exogenous)** | salient stimuli capture attention | superior colliculus, salience maps, ventral attention network (TPJ, ventral frontal) |
| **top-down (endogenous)** | goal-directed selection | dorsal attention network: frontal eye fields + intraparietal sulcus |
| **spatial / feature / object** | select a location, a feature (red), or a whole object | |
| **alerting / arousal** | readiness | locus coeruleus, noradrenaline |

**Mechanisms of attentional modulation** [LIT]:
- multiplicative gain increase on attended neurons (McAdams & Maunsell 1999);
- the **normalization model of attention**: attention multiplies the stimulus drive before divisive normalization (Reynolds & Heeger 2009);
- **biased competition**: stimuli compete for representation; attention biases the competition (Desimone & Duncan 1995);
- reduced noise correlations between neurons;
- enhanced gamma synchrony with downstream areas (communication through coherence, Fries 2015) [DEBATED];
- thalamic gating via TRN and pulvinar.

## Decision-making

Evidence accumulation to a bound: LIP and FEF neurons ramp at a rate proportional to evidence until a threshold triggers a choice, matching the **drift–diffusion model** of reaction times and accuracy (Gold & Shadlen 2007) [LIT; single-trial ramps vs steps DEBATED]. See `03-math-models/12-bayesian-and-predictive.md`.

## Modeling notes

Bump attractors for WM, short-term synaptic plasticity models, PBWM gating, normalization models, drift–diffusion, and RNNs trained on cognitive tasks (Mante et al. 2013; Yang et al. 2019) as hypothesis generators.
