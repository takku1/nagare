# Phase B: the Nagare lesion protocol

This is the main deliverable of the neuropsychology directory. It is a set of interventions on the Held Present components, each with the human syndrome it models and the predicted double dissociation [PRED]. Interventions use the OIF set (clamp, freeze, lesion, cut, inject).

## Components and lesions

| Component | Lesion | Human analogue |
|---|---|---|
| S write (η) | `freeze_S` after study, or η → 0 | anterograde amnesia (H.M., TGA) |
| stored bindings (S content) | erase a random fraction of S, or add noise | retrograde amnesia / semantic dementia |
| hold gate (slots, a = 0) | force gates open (a = 1) | STM deficit (K.F.) / failure to maintain |
| relevance head ρ | randomize or zero ρ | goal neglect / environmental dependency |
| release r | disable release | stuck-in-set perseveration |
| monitor (occupancy, currency) | remove it from the feedback to f | anosognosia / confabulation / binding swaps |
| long-range edges | cut graph edges beyond a distance | disconnection / split brain |
| modulator gain m | scale the gain down | context-maintenance failure (Cohen & Servan-Schreiber) |
| readout access | clamp the readout from part of z | neglect / blindsight (processing without report) |

## Predicted double dissociations

| # | Lesion A → spares / impairs | Lesion B → spares / impairs | Human pair |
|---|---|---|---|
| D1 | S write frozen → immediate hold and old bindings spared; new delayed recall impaired | hold gate open → delayed recall of bound pairs spared; recall after distractors (G4/B1) impaired | H.M. vs K.F. |
| D2 | ρ lesion → holding mechanics intact (oracle-cued holding works); self-cued holding at the P2 bound | hold gate lesion → ρ decodable and correct; no holding | goal neglect vs STM deficit |
| D3 | release lesion → entry fine, switching fails (WCST analogue) | entry lesion (g = 0) → switching fine, nothing new held | stuck-in-set vs failure to engage |
| D4 | long-range cut → local holding and grouping intact; global integration (U) and cross-region use fail | local S lesion → global routing intact; local association (grouping, binding) fails | disconnection vs integrative agnosia |
| D5 | readout clamp → z decodable and downstream use intact; report fails | downstream-consumer lesion → report intact for directly read content; use in a second computation fails | blindsight vs … (H1 vs H2, OIF content protocol) |
| D6 | monitor lesion → single-slot holding intact; multi-slot overwrites and swaps rise (P5) | slot-noise lesion → no overwrites; precision falls | binding errors vs precision loss |
| D7 | gain reduction → holding and control fail first, storage later | S noise → storage fails first, holding later | Jacksonian order: least automatic first |

## Protocol (statistical)

1. Train N ≥ 20 seeds per arm.
2. For each lesion, apply fractions f ∈ {0.1, 0.25, 0.5, 0.75}, with k ≥ 10 lesion samples per seed and fraction.
3. Report the full distribution of deficit profiles across tasks, not means alone.
4. Call a dissociation with Crawford–Garthwaite criteria against the intact-seed distribution (`../00-foundations` §4): deficit on A, B normal, and a significant A–B difference.
5. Report error-type distributions (NP11) and graded-lesion curves (NP12).
6. Control: random lesions of matched size, to separate specific dissociations from graceful degradation.
