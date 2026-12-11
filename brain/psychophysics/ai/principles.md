# Phase B: computational principles from psychophysics

Psychophysics supplies **measurement**: how to read out what a system can discriminate, how it decides, and how well it knows its own accuracy, without imposing a mechanism.

| # | Principle | Evidence | Consequence for the design |
|---|---|---|---|
| PP1 | **Separate sensitivity from bias** | SDT | report d′ and criterion for every Nagare readout, not only accuracy. Lesion effects on c vs d′ are different claims |
| PP2 | **Evidence is continuous; decision and report are later stages** | Thurstone; Peirce's confidence-0 discrimination | the OIF split of decodable / effective / reportable has a psychophysical form: d′(probe), d′(behaviour), meta-d′ |
| PP3 | **Confidence ≈ log-odds of being correct** (Peirce 1885 [V]) | the Bayesian confidence hypothesis | the monitor (H5) should output a calibrated log-odds. Test calibration curves |
| PP4 | **Metacognitive efficiency (M-ratio) is a measurable, dissociable quantity** | meta-d′; blindsight; prefrontal TMS | the H5 metric: M-ratio of the monitor's confidence. A lesion of the monitor should drop meta-d′ while sparing d′ |
| PP5 | **Integration to bound gives the speed–accuracy relations** | DDM, LIP ramps | if Nagare uses think steps, test whether accuracy and "time to settle" follow DDM signatures **without a built-in threshold** (the roadmap's measure-without-imposing test) |
| PP6 | **The boundary is a control parameter** | urgency and reward rate | an adaptive think budget (halting) is the boundary analogue; it should rise with the cost of errors |
| PP7 | **Choice time ∝ log(number of alternatives)** | Hick–Hyman | settle time should grow with log(set size) if the medium integrates evidence |
| PP8 | **Leak and inhibition shape the order of evidence weighting** | LCA | the leaky z dynamics should show recency (leak) or primacy (inhibition); measure the temporal weighting kernel by psychophysical reverse correlation |
| PP9 | **Cues combine by reliability, conditional on a common cause** | Ernst & Banks; Körding | multi-source inputs into held content should weight by reliability; large conflicts should segregate rather than average |
| PP10 | **Scalar variability is general** | Weber for magnitude, number and time | a test of the representation: σ ∝ μ in decoded magnitudes |
| PP11 | **Adaptation = normalization re-centred on current statistics** | divisive normalization | the gain modulators m (homeostatic abar) already implement this. Test for aftereffects and a Weber fraction in z |
| PP12 | **Lapses and guessing must be modelled** | psychometric fitting | Nagare benchmarks should fit Ψ with γ and λ, so that a "partial" deficit isn't misread when it is really a lapse |

## Not translated into components

These have no direct Nagare analogue at this stage:
- Stevens' exponents;
- Fechner's metaphysics;
- the specific modality numbers.

They are kept as measurement background.
