# Recurrent Processing Theory (RPT)

**Proponent**: Victor Lamme (2000, 2006, 2010). Related: Lamme & Roelfsema (2000), Supèr, Self, Roelfsema.
**One line**: phenomenal visual experience arises when feedforward activity is met by recurrent (feedback and lateral) activity within sensory cortex; frontal involvement is needed for access and report, not for experience.

## 1. Four stages of visual processing

| Stage | Process | Timing (macaque/human, approx.) | Consciousness |
|---|---|---|---|
| 1 | **Feedforward sweep** through visual hierarchy | V1 ~40–60 ms, IT ~100 ms, PFC ~120–150 ms | unconscious |
| 2 | Feedforward reaches motor/prefrontal; fast categorization, unconscious priming | ~100–150 ms | unconscious |
| 3 | **Local recurrence** within visual cortex: binding, figure-ground, grouping | ~100–200 ms | **phenomenal** (P) |
| 4 | **Widespread recurrence** with fronto-parietal areas | >200 ms | **access** (A), reportable |

Feedforward alone computes features and even rapid categories (Thorpe et al. 1996, ~150 ms animal detection). Recurrence integrates them into a coherent percept.

## 2. Formal picture

Layered network with feedforward $W^{\text{ff}}$, lateral $W^{\text{lat}}$, feedback $W^{\text{fb}}$:

$$x_\ell(t+1) = f\Big(W^{\text{ff}}_{\ell}\, x_{\ell-1}(t) + W^{\text{lat}}_{\ell}\, x_\ell(t) + W^{\text{fb}}_{\ell}\, x_{\ell+1}(t)\Big)$$

- Pure feedforward: $W^{\text{lat}} = W^{\text{fb}} = 0$; response at layer $\ell$ is a fixed function of input after $\ell$ steps.
- With recurrence: responses evolve, settle toward an attractor, and late activity reflects context outside the classical receptive field.
- **Contextual modulation** of a V1 neuron = its late response depending on surround, carried by feedback from higher areas.

Algorithmic vs implementational recurrence (Butlin et al. 2023): RPT requires processing in which outputs of a module feed back into the same module, not merely recurrent wiring.

## 3. Key evidence

| Finding | Source | Status |
|---|---|---|
| **Figure-ground modulation** in V1 appears ~100 ms after onset, later than the feedforward response | Lamme 1995 | [established] |
| FGM present when the monkey reports the figure, absent when it misses it; early response unchanged | Supèr, Spekreijse & Lamme 2001 | [supported] |
| Anesthesia abolishes FGM but spares the feedforward response | Lamme, Zipser & Spekreijse 1998 | [supported] |
| Backward masking leaves feedforward response intact, cuts recurrent phase | Lamme et al. 2002; Fahrenfort et al. 2007 | [supported] |
| TMS to V1 at ~80–120 ms after stimulus disrupts awareness; MT→V1 feedback needed for moving phosphene awareness | Pascual-Leone & Walsh 2001 | [supported] |
| Feedforward driven by AMPA, recurrent/FGM by NMDA receptors | Self et al. 2012 | [supported] |
| Recurrence needed for "challenge" images in core object recognition | Kar et al. 2019 | [supported] |
| Visual awareness negativity (VAN) ~200 ms, posterior, survives no-report | Koivisto & Revonsuo 2010; Dembski et al. 2021 | [supported] |

## 4. The overflow connection

RPT implies phenomenal content can be richer than reported content (stage 3 without stage 4). Fits Block's overflow and Sperling partial report; also iconic and fragile memory (Sligte et al. 2008, Landman et al. 2003).

## 5. Critiques

1. **Unfalsifiability of P without A**: if stage-3 experiences can't be reported, how do we know they are experiences? (Cohen & Dennett 2011.)
2. **Recurrence is everywhere**: unconscious processes also involve recurrence (e.g., in blindsight pathways, in sleep). Need a criterion for *which* recurrence.
3. **Unfolding argument**: feedforward networks can match any recurrent net's I/O (over finite time).
4. **Visual-only**: generalization to other modalities, thoughts, emotions is underdeveloped.
5. **Granularity**: how long, how many areas, how much recurrence suffices?

## 6. Connections

- **IIT**: both posterior, both require reentry. IIT gives a quantity; RPT gives a mechanism. Feedforward ⇒ Φ = 0 matches RPT's feedforward ⇒ unconscious.
- **PP**: recurrence = prediction/error exchange between levels.
- **GNWT**: stage 4 ≈ ignition. GNWT calls stage 3 "preconscious"; RPT calls it conscious. The dispute is largely about whether preconscious states are experienced.
- **Dynamical systems**: recurrent settling = convergence to an attractor; see `03-dynamics/01`.
