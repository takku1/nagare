# cognitive-psychology/: what the mind does

Cognitive psychology studies how minds take in, hold, transform and use information, through behavioural experiments and formal models. Phase A (the core) is general science with no project framing. Phase B (`ai/`) reads it for AI and Nagare.

## Layout

```
cognitive-psychology/
├── README.md
├── MANIFEST.md                       10 public-domain raw texts: source, basis, bytes, SHA-256
├── references.md                     [V] primary texts, [K] modern literature by topic
├── 00-foundations/01-methods-and-measures.md    chronometry, SDT, K, mixture models, savings
├── 01-attention/01-selection-and-interference.md   early/late selection, Stroop, blink, PRP, switching, stopping, TVA
├── 02-working-memory/01-models-and-capacity.md     models, slots vs resources, active vs latent, interference
├── 03-long-term-memory/01-organization.md         forgetting, interference, order models, chunking, reconstruction, consolidation
├── 04-representation/01-imagery-categories-analogy.md   rotation, GCM, generalization, structure mapping
├── 05-judgment-decision/01-evidence-and-choice.md       SPRT, DDM, Hick, prospect theory, heuristics, Bayes
├── 06-learning-and-transfer/01-practice-skill-transfer.md   Rescorla–Wagner, practice laws, automaticity, transfer
├── paradigms.md                      every paradigm as a task spec with its human signature
├── laws.md                           every quantitative relationship, with fit range and failure cases
├── maps/primary-sources.md           line-anchored claims from the raw texts and what became of them
├── raw/                              downloaded texts (see MANIFEST)
└── ai/                               PHASE B
    ├── principles.md                 18 computational principles (CP1–CP18)
    ├── benchmarks.md                 13 Nagare benchmarks (B1–B13), prioritized
    ├── dissociations.md              8 dissociations for the OIF lesion protocol
    └── mapping.md                    verdicts on H1–H5 and P1–P5, with proposed revisions
```

## Reading paths

| Goal | Path |
|---|---|
| the field in brief | each topic file's "Summary of principles" |
| holding information | 02, then 01 §3, then 03 §2 |
| the math | `laws.md`, then 00, 05, 03 §3 |
| what this means for Nagare | `ai/mapping.md`, then `ai/benchmarks.md` (B1 first) |

## Status

- **Phase A:** complete (v0.1).
- **Phase B:** complete (v0.1).

Numbers marked [K] are from the standard literature and were not re-checked this session. Gestalt psychology has its own directory (`../gestalt/`, planned).
