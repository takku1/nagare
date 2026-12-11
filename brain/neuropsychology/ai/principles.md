# Phase B: computational principles from neuropsychology

Neuropsychology is the field of dissociations, so its main contribution is a **lesion protocol**: which components of the Held Present design should come apart, and how each failure should look.

| # | Principle | Evidence | Consequence for the design |
|---|---|---|---|
| NP1 | **Writing to storage, holding in the present, and old storage are three separable functions** | H.M., TGA, anaesthetic amnesia: span and rehearsal intact, nothing written; remote memory spared (01) | maps directly onto the HPM: freezing the S write should spare the present (immediate holding) and old bindings, and abolish new delayed recall. A clean RDM-01 test with the existing `freeze_S` flag |
| NP2 | **Long-term learning does not need an intact short-term store** (K.F.) | Shallice & Warrington 1970 (01 §3) | consistent with RDM-01: binding into S works while holding fails [DEV]. The write path need not pass through the slots; the HPM should write from z, not from h |
| NP3 | **Relational binding needs the binding system even over seconds** | hippocampal amnesics fail item–location tasks at short lags (01 §3) | refines the HPM: *relations* live in S (bindings) even when short-term; slots hold items or keys. The present holds pointers, and S holds structure |
| NP4 | **Information can guide behaviour without being available for report** | blindsight; implicit processing in neglect; covert face recognition; priming in amnesia (02, 03) | the OIF content protocol needs separate measures for *decodable*, *behaviourally effective* and *reportable*. H1 without H2 is a real, common state |
| NP5 | **Capacity counts objects; grouping decides what is an object** | simultanagnosia: two joined objects seen as one (02 §3) | independent support for Gestalt GP2: slots hold groups |
| NP6 | **Holding a rule ≠ using the rule** | WCST patients state the rule and still perseverate; goal neglect (04) | decodability of a goal in z does not show control. H2 needs a causal test: clamp or remove the goal representation and measure the effect on behaviour |
| NP7 | **Perseveration is three different failures** | recurrent / stuck-in-set / continuous (Sandson & Albert; 04 §2) | three components: (i) latent traces in S re-intrude (interference); (ii) the gate fails to release a held set (γ); (iii) output fails to stop. Each should be separately inducible |
| NP8 | **Without goal maintenance, behaviour is captured by the environment** | utilization behaviour, environmental dependency (03, 04) | lesioning the relevance head ρ should make the HPM fall back to salience gating, so performance drops to the P2 bound. A direct test of P2 through a lesion |
| NP9 | **Self-monitoring is separately damageable, and its failure produces confident error** | anosognosia; confabulation as reality-filter failure (01 §4, 02 §4) | the monitor (H5) must tag held or retrieved content as *current* or not. Without that check the system acts on stale content confidently. Adds a "currency" bit to the monitor |
| NP10 | **Global availability needs long-range connections; deficits follow disconnections** | split brain; Wernicke's conduction aphasia; Geschwind (02, 03) | cut tests on long-range ring edges: content held locally but not shared means H1 without H2 |
| NP11 | **Error type is set by attractor dynamics, not by lesion site** | deep dyslexia models (05) | analyse Nagare lesion results by *error-type distributions*, not just accuracy |
| NP12 | **The newest, least automatic, highest-level functions fail first** (Ribot, Jackson) [V] | regression gradients | graded-lesion prediction: holding (newest, least automatic) degrades before well-practised S-stored mappings as lesion fraction rises |
| NP13 | **Lower gain impairs maintained context first** | Cohen & Servan-Schreiber 1992 (05) | lowering the gain of the modulators m should hit holding and control before storage |
| NP14 | **Small networks yield spurious double dissociations** | Bullinaria & Chater 1995 (05) | the lesion protocol must use many seeds and report distributions with single-case statistics |

## Not translated into components

These phenomena have no direct Nagare analogue at this stage:
- specific aphasia subtypes;
- prosopagnosia;
- apraxia subtypes;
- Iowa Gambling and somatic markers (they belong to `../affective/`).

The general lessons from these are kept (NP4, NP10).
