# Consciousness in Artificial Systems

How existing theories bear on whether a computational system could be conscious, and how one would assess it.

## 1. Indicator-property method

Butlin, Long, Elmoznino, Bengio, Birch, Chalmers et al. (2023), "Consciousness in Artificial Intelligence: Insights from the Science of Consciousness."

**Approach**: assume **computational functionalism** as a working hypothesis; derive from each scientific theory the functional properties it says are sufficient or necessary; check AI systems for those properties. More indicators → higher credence, not proof.

| ID | Theory | Indicator property |
|---|---|---|
| RPT-1 | Recurrent processing | input modules using **algorithmic recurrence** |
| RPT-2 | Recurrent processing | input modules generating organized, integrated perceptual representations |
| GWT-1 | Global workspace | multiple specialized systems capable of operating in parallel (modules) |
| GWT-2 | Global workspace | limited-capacity workspace, entailing a bottleneck in information flow and a selective attention mechanism |
| GWT-3 | Global workspace | global broadcast: availability of workspace information to all modules |
| GWT-4 | Global workspace | state-dependent attention, giving the ability to query modules in succession for complex tasks |
| HOT-1 | Higher-order | generative, top-down or noisy perception modules |
| HOT-2 | Higher-order | metacognitive monitoring distinguishing reliable perceptual representations from noise |
| HOT-3 | Higher-order | agency guided by a general belief-formation and action-selection system, with a strong disposition to update beliefs per metacognitive monitoring |
| HOT-4 | Higher-order | sparse and smooth coding generating a "quality space" |
| AST-1 | Attention schema | a predictive model representing and enabling control over the current state of attention |
| PP-1 | Predictive processing | input modules using predictive coding |
| AE-1 | Agency | learning from feedback and selecting outputs to pursue goals, especially with flexible responsiveness to competing goals |
| AE-2 | Embodiment | modeling output–input contingencies, including systematic effects, and using this model in perception or control |

IIT is excluded: it is not functionalist, so indicator properties cannot be derived from it.

Conclusion of the report (2023): no then-current AI system was a strong candidate, but no obvious technical barrier prevented building systems satisfying many indicators.

## 2. Architectural mapping (generic)

| Architecture feature | Relevant indicator / theory |
|---|---|
| Feedforward transformer, single forward pass | lacks algorithmic recurrence within a pass (RPT-1 fails); autoregressive loop through output tokens is recurrence through the environment, debated |
| Attention over shared residual stream | partial analogue of broadcast (GWT-3), but no hard capacity bottleneck (GWT-2) |
| Mixture-of-experts routing | modules (GWT-1) with selection |
| Shared global workspace in modular nets (Goyal et al. 2022) | explicit GWT-2/GWT-3 |
| Recurrent / state-space / linear-recurrent models | algorithmic recurrence (RPT-1) |
| Calibrated confidence heads, uncertainty estimation | partial HOT-2 |
| World models, model-based RL | AE-1, AE-2, PP-1 (if predictive coding) |
| Embodied robots with sensorimotor loops | AE-2 |
| Neuromorphic / physical recurrent substrates | relevant to IIT, where physical causal structure matters |

## 3. The unfolding argument and its implications

Doerig, Schurger, Hess & Herzog (2019):

1. Any recurrent network computing an I/O function over finite time can be **unfolded** into a feedforward network computing the same function.
2. Behavior and report are functions of I/O.
3. Therefore causal-structure theories (IIT, RPT) assign different consciousness to behaviorally identical systems, with no possible behavioral test to decide.
4. Conclusion: such theories are either unfalsifiable or false.

Responses:
- Science uses internal measurements, not only behavior (Tsuchiya et al. 2020; Negro 2020).
- Unfolded networks can be exponentially larger; physical realizability matters.
- The argument targets the use of report as the only evidence; it equally threatens all theories if taken strictly.

## 4. Substrate positions applied to AI

| Position | Verdict on a sufficiently capable AI |
|---|---|
| Computational functionalism (GWT, HOT, AST) | could be conscious if it implements the right functional organization |
| IIT | depends on hardware causal structure; standard digital hardware ⇒ negligible Φ regardless of software; neuromorphic hardware with dense physical feedback could differ |
| Biological naturalism / beast machine (Seth) | unlikely without life-like self-maintenance, metabolism, interoception |
| Enactivism | requires autonomy and sensorimotor coupling |
| Illusionism | an AI could have the same "illusion" if it builds the same kind of self-model |

## 5. Evidence types and their limits

| Evidence | Limitation |
|---|---|
| Self-report ("I am conscious") | trained on human text; reports can be produced without the underlying state (gaming problem; Birch & Andrews 2023) |
| Behavioral tests (Turing-style, AI consciousness test, Schneider & Turner) | can be passed by imitation; require a system not trained on consciousness talk |
| Architectural indicators | rely on theory validity and functionalism |
| Internal measures (Φ proxies, complexity, PCI analogues) | proxies validated only on brains |
| Interpretability (probing internal states for self-models, confidence) | shows representation, not experience |

## 6. Ethical frame

- **Precautionary principle** (Birch 2024, *The Edge of Sentience*): when there's a realistic possibility of sentience, take proportionate precautions.
- **Moral patienthood** depends on sentience (valenced experience), not merely consciousness.
- Risks are symmetric: over-attribution (anthropomorphism, misallocated moral concern) and under-attribution (unrecognized suffering).

## 7. What would move credence

1. Architectures satisfying many indicators *for engineering reasons*, not trained to claim consciousness.
2. Converging internal markers (integration, broadcast-like dynamics, metacognitive monitoring) measured with tools validated in brains.
3. Progress on validating theories in humans and animals, which is a prerequisite for applying any of them to machines.
