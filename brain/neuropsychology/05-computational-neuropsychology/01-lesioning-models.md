# Computational neuropsychology: lesioning models

Train a model, damage it, and compare its breakdown with patients. All [K].

## 1. Landmark models

| Model | Architecture | Lesion | Reproduces |
|---|---|---|---|
| **Hinton & Shallice 1991; Plaut & Shallice 1993** (deep dyslexia) | orthography → semantics with **attractor** clean-up units | remove units or connections anywhere | semantic errors (*forest* → "trees"), visual errors, mixed errors, the concreteness effect, all from *any* lesion site. Attractor basins make the error pattern a property of the dynamics, not of the site |
| **Farah & McClelland 1991** (category-specific semantics) | semantic memory with visual and functional features; living things are mostly visual | damage visual semantic units | living-things deficit, plus loss of functional knowledge about living things (no category modules) |
| **Plaut, McClelland, Seidenberg & Patterson 1996** (reading) | orthography ↔ phonology, plus a semantic path | weaken the semantic path | surface dyslexia: exception words regularized |
| **Cohen & Servan-Schreiber 1992** (context and PFC) | context layer maintains task context; gain (dopamine) modulates it | reduce gain in the context layer | schizophrenia-like failures on Stroop, CPT-AX and lexical disambiguation: loss of maintained context |
| **Cohen, Dunbar & McClelland 1990** (Stroop) | see `../../cognitive-psychology/01` | weaken task-demand units | larger interference, as in frontal patients |
| **Mozer & Behrmann 1990** (neglect) | MORSEL: attention gradient over a retinotopic map | skew the attention gradient | word-level neglect dyslexia patterns |
| **Rogers et al. 2004** (semantic dementia) | hub-and-spoke: modality-specific spokes plus an anterior-temporal hub | progressive hub damage | typicality-graded loss and overgeneralization in naming and drawing (atypical features drop out first) |

## 2. Types of lesion and their signatures

| Lesion | Implementation | Typical behaviour |
|---|---|---|
| Unit removal | zero a fraction of units | graceful degradation; error patterns set by attractor structure |
| Connection pruning | zero a fraction of weights | similar, often milder |
| Weight noise | add Gaussian noise to weights | broad, increasing confusions |
| Gain reduction | scale the activation-function slope | fails to maintain context and to resolve competition |
| Disconnection | cut a pathway between modules | specific inability to transfer information; within-module function intact |
| Hub lesion | damage high-degree nodes | widespread deficits beyond the lesion (diaschisis); network-level syndromes (Gratton et al. 2012) |

## 3. Methodological cautions

- **Spurious double dissociations.** Small networks show double dissociations from random lesions of a single system (Bullinaria & Chater 1995). Use many lesion samples and large networks, and report distributions.
- **Graceful degradation is the null model.** Mass action (Lashley) is the default for distributed systems. A selective deficit needs a reason.
- **Lesion vs relearning.** Retraining after a lesion models recovery and can change the deficit pattern (Plaut 1996).

## Summary of principles

1. Error *types* can be fixed by the system's dynamics (attractors) rather than by where it was damaged.
2. Selective deficits can come from how knowledge is distributed over feature types, without modules.
3. Gain or maintenance lesions model context and control failures.
4. Double dissociations from one network are possible, so statistical lesion protocols are needed.
5. Graceful degradation is the null; specificity is the finding.
