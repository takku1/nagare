# brain/ research roadmap

The checklist for building out the rest of the brain-and-mind library. Each discipline gets a research directory, built in two phases:

- **Phase A, the core:** clean, general, standard science and math, with no Nagare framing.
- **Phase B, the AI consolidation:** a separate layer that reads the core for AI and Nagare.

Once every directory has both phases, one cross-library consolidation updates the Held Present concept.

Last updated: 2026-12-10.

---

## Standing rule for every directory

> **Extract computational principles, mathematical relationships, experimental paradigms, observed limitations and causal evidence. Do not translate every phenomenon into an architectural component.**

A phenomenon earns a place in Phase B only if it does at least one of:

- gives a **benchmark**: a paradigm we can run as a small task;
- gives a **dissociation**: two capacities that can fail separately;
- gives a **quantitative law**: something a medium could reproduce or violate;
- **constrains or tests** an existing claim: H1–H5, P1–P5, or the OIF indicators.

## Sourcing policy

| Kind | Rule |
|---|---|
| Public domain (US: published before 1931; author-death rules for others) | download full text into `raw/`, with a SHA-256 and source URL in `MANIFEST.md` |
| Open license (CC BY, CC BY-SA; arXiv and PMC open-access papers) | download, keep the license with the file |
| Copyrighted books and papers | cite and summarize in our own words; never download |
| Every quote | anchored to a line in a file under `raw/` |

---

## Map of the territory

| Domain | Disciplines | Status |
|---|---|---|
| 01 Physical substrate | neurophysiology, neuroanatomy, neurochemistry | **done**: `01-neuroscience/` (22 files) |
| 02 Dynamical organization | neural dynamics, plasticity, regulation | **done**: `03-math-models/`, `02-model-families/` |
| 03 Cognitive function | cognitive psychology, **Gestalt**, psychophysics, cognitive science | cognitive psychology and Gestalt **done**; psychophysics and cognitive science planned |
| 04 Cognitive disruption | neuropsychology, computational psychiatry | neuropsychology **done**; computational psychiatry planned |
| 05 Cognitive development | developmental psychology, comparative cognition, evolutionary neuroscience | developmental **done**; others planned |
| 06 Motivation and behavior | affective neuroscience, decision science, behavioral neuroscience, embodied cognition | planned |
| 07 Symbolic organization | psycholinguistics, conceptual representation, inner speech | planned (later) |
| 08 Mind and awareness | philosophy, consciousness science, phenomenology | **mostly done**: `philosophy/`, `consciousness/`; phenomenology planned |

---

## Directory template (definition of done)

Every new directory `brain/<name>/` has this layout:

```
<name>/
├── README.md            scope, reading path, status checklist
├── MANIFEST.md          every raw file: source, license basis, bytes, SHA-256
├── references.md        full bibliography, verification marks [V] [K] [!]
├── 00-foundations/      definitions, history, methods
├── 01-<topic>/ ...      one file per topic: concepts, models, equations, evidence, limits
├── paradigms.md         every experimental paradigm as a task spec: input, measure, known human/animal result
├── laws.md              every quantitative relationship, with its fit range and failure cases
├── raw/                 downloaded public-domain and open-license texts
├── maps/                argument or evidence maps of primary sources, line-anchored
└── ai/                  PHASE B only: AI-framed consolidation
```

**Phase A is done when:**
- [ ] every topic file states concepts, models, math, causal evidence and limits;
- [ ] `paradigms.md` and `laws.md` are complete;
- [ ] references are checked;
- [ ] raw texts are downloaded, verified and listed in `MANIFEST.md`;
- [ ] none of it mentions Nagare.

**Phase B is done when `ai/` holds:**
- [ ] `principles.md`: computational principles, each with its evidence;
- [ ] `benchmarks.md`: paradigms turned into Nagare-runnable task specs;
- [ ] `dissociations.md`: double-dissociation tests for the OIF lesion protocol;
- [ ] `mapping.md`: how each finding bears on H1–H5, P1–P5 and the OIF indicators, with what it supports, contradicts or leaves open.

---

## Checklist

Ordered by priority for Nagare's current direction (subjective scores out of 100).

### 1. Cognitive psychology (100): `cognitive-psychology/` (**done**, v0.1)

Phase A:
- [x] Attention and interference: selective attention, Stroop, attentional blink, task switching, inhibition, flanker, PRP
- [x] Working memory: Baddeley–Hitch, Cowan's embedded processes, capacity limits (4 ± 1), complex span, n-back, binding in WM, activity-silent WM
- [x] Memory organization: serial position (primacy and recency), chunking, proactive and retroactive interference, encoding specificity, reconstruction, consolidation, spacing
- [x] Mental representation: mental rotation (Shepard–Metzler), imagery, categorization (prototype vs exemplar), analogy (structure mapping)
- [x] Judgment and decision-making: evidence accumulation, heuristics and biases, confidence
- [x] Math: search slopes, capacity estimates (K = N(H−FA)), forgetting curves, the generalized context model, SIMPLE and TCM serial-recall models
- [x] Raw sources (public domain):
  - Ebbinghaus, *Memory* (1885; English 1913)
  - James, *Principles of Psychology*: already in `philosophy/raw/`, link it rather than copy
  - Titchener
  - Jastrow
- [x] `paradigms.md`, `laws.md`, MANIFEST

Phase B:
- [x] Map Stroop, the attentional blink and retro-cue paradigms onto G4 (holding through distractors) and P2 (relevance vs surprise)
- [x] Use the WM capacity literature to test the K-slot assumption of the Held Present Machine (slots vs resources)
- [x] Check activity-silent WM against the storage-vs-presence distinction

### 2. Gestalt psychology (rabbit hole, inside priority 1): `gestalt/` (**done**, v0.1; Ehrenfels 1890, Wertheimer 1923 and Korte 1915 not yet located)

Phase A:
- [x] Grouping principles: proximity, similarity, closure, continuity, common fate, figure–ground, Prägnanz
- [x] Field theory and isomorphism (Köhler); productive thinking and insight (Wertheimer, Duncker)
- [x] Modern formal work: the Bayesian account of Prägnanz, association fields, contour integration, perceptual organization as inference, the Wagemans et al. 2012 century review
- [x] Math: association-field kernels, grouping strength as a likelihood, minimum description length, energy-minimization models of figure–ground
- [x] Raw sources (US public domain, pre-1931):
  - Wertheimer 1923 (German)
  - Koffka, *The Growth of the Mind* (English 1924)
  - Köhler, *The Mentality of Apes* (1925) and *Gestalt Psychology* (1929)
  - check status: Koffka, *Principles* (1935); Ellis, *Source Book* (1938)

Phase B:
- [x] Wholes from interacting parts: grouping as a fixed point of local interactions (connects to IIT integration, the RDM plastic kernel and unity U)
- [x] Grouping benchmarks for a ring or graph medium (contour integration, common fate)
- [x] Insight as reorganization: a candidate account of the "commitment regime" (theory §1.1)

### 3. Neuropsychology (95): `neuropsychology/` (**done**, v0.1; Head 1926 restricted; Lichtheim, Lissauer, Liepmann and Dejerine not yet located)

Phase A:
- [x] Logic of dissociation: single vs double dissociation, the cognitive-neuropsychology assumptions (modularity, transparency, subtractivity), and their critiques
- [x] Syndromes:
  - anterograde amnesia (H.M.)
  - hemispatial neglect
  - blindsight
  - aphasias (Broca, Wernicke, conduction)
  - agnosias
  - apraxia
  - perseveration and the dysexecutive syndrome (the Wisconsin Card Sorting Test)
  - split brain
  - anosognosia
- [x] Lesion-network mapping and TMS virtual lesions as causal methods
- [x] Raw sources (public domain):
  - Harlow on Phineas Gage (1848, 1868)
  - Broca (1861)
  - Wernicke (1874)
  - Hughlings Jackson's selected writings
  - Head, *Aphasia* (1926)
  - Lashley, *Brain Mechanisms and Intelligence* (1929)
  - Liepmann on apraxia

Phase B:
- [x] Turn the dissociation table into lesion experiments. Can composition break while memory is spared? Can regulation break while recognition is spared? Can content stay decodable but become inaccessible (blindsight and neglect as the H1-without-H2 case)?
- [x] Perseveration as a release failure: the γ term of the hold criterion
- [x] Amnesia as a write-path lesion: the S-write blocked, the present intact

### 4. Developmental psychology (90): `developmental/` (**done**, v0.1)

Phase A:
- [x] Object permanence (A-not-B), habituation and dishabituation, statistical learning (Saffran 1996), schemas, assimilation and accommodation, concept formation, executive and metacognitive development, transfer
- [x] Models: the connectionist A-not-B model (Munakata), dynamic field theory (Thelen, Schöner), habituation as comparator-model prediction error
- [x] Raw sources (public domain):
  - Preyer, *The Mind of the Child* (1882, English 1888)
  - Baldwin, *Mental Development* (1895)
  - Koffka, *Growth of the Mind*: shared with `gestalt/`
  - ~~Piaget is under copyright: cite only~~. Correction: the 1926–1929 English translations are public domain in the US and were downloaded; later works are cited only.
  - Also added: Darwin 1877, Binet & Simon 1916, Stern 1924

Phase B:
- [x] A developmental curriculum: environments of rising demand in which holding, composition and regulation each become useful, not modules to install
- [x] Map A-not-B onto P2/P3 (a perseverative gate vs a relevance gate) and habituation onto surprise-driven writing

### 5. Psychophysics (85): `psychophysics/` (**done**, v0.1)

Phase A:
- [x] Weber–Fechner, Stevens' power law, signal detection theory (d′, criterion, ROC), JNDs, psychometric functions, adaptation, cue combination (inverse-variance weighting), drift-diffusion and race models, speed–accuracy tradeoff, Hick's law
- [x] Math: the full derivations (Fechner's integration, SDT likelihood ratio, DDM first-passage times, maximum-likelihood cue combination)
- [x] Raw sources (public domain):
  - Fechner, *Elemente der Psychophysik* (1860, German)
  - Weber, *De Tactu*
  - Thurstone, "A law of comparative judgment" (1927)
- [x] Open data: psychometric and DDM datasets with open licenses

Phase B:
- [x] Measure without imposing: does a medium develop evidence-strength → accuracy → latency relations (DDM signatures) with no built-in threshold?
- [x] Link SDT to the OIF metacognitive indicators (meta-d′, M-ratio)

### 6. Comparative cognition (80): `comparative-cognition/` (**done**, v0.1)

Phase A:
- [x] Cephalopods (distributed control), corvids (planning, caching, tool use), insects (navigation, the bee and ant path integrator, the mushroom body), fish, non-neural systems (*Physarum*, bacterial chemotaxis)
- [x] Minimal conditions for cognition: Lyon's basal cognition, Godfrey-Smith
- [x] Raw sources (public domain):
  - Darwin, *Descent of Man* (1871) and *Expression of the Emotions* (1872)
  - Romanes, *Animal Intelligence* (1882)
  - Lloyd Morgan, *Introduction to Comparative Psychology* (1894)
  - Jennings, *Behavior of the Lower Organisms* (1906)
  - Washburn, *The Animal Mind* (1908)
  - Thorndike, *Animal Intelligence* (1911)
  - Köhler, *Mentality of Apes* (1925): shared with `gestalt/`
  - von Frisch's pre-1931 papers

Phase B:
- [x] Which capacities need which organization: a table of capacity × minimal mechanism, to keep Nagare from assuming a human brain plan
- [x] The insect central complex as an existence proof of small-network holding (ring attractor path integration) next to P3

### 7. Cognitive science (75): `cognitive-science/` (**done**, v0.1)

Phase A:
- [x] Marr's three levels; symbolic vs connectionist (Fodor–Pylyshyn systematicity); cognitive architectures (ACT-R, Soar, GWT/LIDA); the binding problem; compositionality and variable binding (VSA/HRR, tensor products)
- [x] Open sources: the Stanford Encyclopedia of Philosophy (cite only); ACT-R documentation; arXiv papers

Phase B:
- [x] Systematicity as a benchmark family (connects to chain(k) and P4)
- [x] ACT-R buffers as an existing slot architecture: compare with the Held Present Machine

### 8. Affective neuroscience and decision science (65): `affective/` (**done**, v0.1)

Phase A:
- [x] Panksepp's systems, appraisal theory, valence and arousal, reward prediction error, the dopamine debates, opportunity cost and tonic dopamine, interoception, somatic markers
- [x] Raw sources (public domain):
  - Darwin, *Expression* (1872): shared
  - James, "What is an emotion?" (1884)
  - Cannon, *Bodily Changes in Pain, Hunger, Fear and Rage* (1915)

Phase B:
- [x] Valuation as the relevance signal ρ: where does "this is needed" come from?
- [x] Map modulators m onto neuromodulator roles

### 9. Psycholinguistics (50): `psycholinguistics/` (**done**, v0.1)

Phase A:
- [x] Sentence processing (garden paths, surprisal theory, dependency-locality cost), lexical access, inner speech (Vygotsky, Fernyhough), language and thought (Whorf and its critiques)
- [x] Raw sources (public domain): Saussure (1916, French), Sapir, *Language* (1921)

Phase B:
- [x] Dependency locality as a holding cost (G4 in language form)
- [x] Surprisal vs relevance in parsing (P2 again)

### 10. Computational psychiatry (45): `computational-psychiatry/` (**done**, v0.1)

Phase A:
- [x] Aberrant precision (psychosis), learned helplessness, compulsivity as habit-goal imbalance, attractor accounts of rumination and depression, the Bayesian brain in autism
- [x] Models: HGF, RL parameter fitting, attractor depth

Phase B:
- [x] Failure modes of regulation: stuck latch (rumination), over-open gate (distractibility), mis-set precision
- [x] Each failure mode as a parameter regime of the Held Present Machine and Nagare

### 11. Phenomenology (25): `phenomenology/` (alongside `philosophy/`) (**done**, v0.1)

Phase A:
- [x] Husserl's retention–primal impression–protention (internal time-consciousness), Merleau-Ponty's body schema, neurophenomenology (Varela)
- [x] Raw sources: public domain where it exists (Husserl's 1900–1913 German texts); English translations are mostly under copyright and cited only

Phase B:
- [x] Retention and protention as the formal time-structure of the held present (extends M2 and James's specious present)

### Later: evolutionary neuroscience, behavioral neuroscience, embodied cognition

- [x] `evolutionary/` (**done**, v0.1): progressive organizational complexity (Cisek's phylogenetic refinement, Striedter)
- [x] `embodied/` (**done**, v0.1): closed-loop sensorimotor contingencies, enactivism, active inference in agents
- [x] behavioral neuroscience: folded into `affective/` + `computational-psychiatry/`

---

## Final consolidation (after Phase B is complete everywhere)

- [x] `brain/SYNTHESIS.md` (**done**, v0.1; with `brain/UNDERLYING-ANALYSIS.md`): one AI-framed consolidation across all directories. List the principles with the most independent support across disciplines, the dissociations, and the benchmark suite.
- [x] (revisions appended, v0.2 rewrite pending) Update `docs/archive/2026-12-11-pre-core-nagare/Held-Present-Concept.md` and `Held-Present-Discrete-Design.md`: confirm, revise or drop each of H1–H5 and P1–P5 against the evidence.
- [x] (specified in `brain/SPECS.md`; `tasks.py` integration handed to the Nagare agent) Add the paradigm-derived benchmarks to the OIF and the Nagare task suite (`nagare/rdm/tasks.py`).
- [x] Update `brain/README.md`, `docs/STATUS.md`.

## Progress log

| Date | Item | Note |
|---|---|---|
| 2026-12-10 | roadmap | created |
| 2026-12-10 | 1. cognitive psychology | Phase A: 6 topic files, paradigms, laws, primary-source map, 10 public-domain raw texts. Phase B: 18 principles, 13 benchmarks, 8 dissociations, mapping. Main finding: activity-silent WM puts H1 under tension; the present should be split into an active focus plus latent priority storage. RDM-01's G4 failure is a retro-cue failure (B1) |
| 2026-12-10 | 2. Gestalt | Phase A: 4 topic files, paradigms, laws, primary-source map, 8 public-domain raw texts. Phase B: 12 principles, 11 benchmarks, 6 dissociations, mapping. Main finding: slots should hold *groups* (an organization stage before entry); unity U becomes measurable (cut stability plus grouping-law fit); adaptation is a built-in release mechanism; multistability and insight are behavioural signatures of the commitment regime |
| 2026-12-10 | 3. Neuropsychology | Phase A: 5 topic files, paradigms, laws, map, 8 public-domain raw texts (Harlow ×2, Broca FR, Wernicke, Wilbrand, Ribot, Jackson, Lashley). Phase B: 14 principles, **the lesion protocol D1–D7**, 9 benchmarks, mapping. Findings: storage vs presence has its strongest evidence here (H.M. vs K.F.); H2 must be causal, not decodable; the monitor needs a currency tag; relations live in S even short-term. NB1 (freeze_S + delay) is runnable on RDM-01 today |
| 2026-12-10 | NB1 run (neuropsychology → Nagare) | z wipe spares recall (0.92); S-write lesion abolishes it even at D=0 (0.155): single dissociation. RDM-01 has no present at all; see `neuropsychology/ai/benchmarks.md` |
| 2026-12-10 | 4. Developmental | Phase A: 5 topic files plus paradigms, laws, map; 9 public-domain raw texts (Darwin, Preyer ×2, Baldwin, Binet & Simon, Stern, Piaget 1926/28/29). Phase B: 14 principles, the **curriculum C0–C7** (hold → select → compose → regulate), 7 benchmarks, 6 developmental dissociations, mapping. Key finding: A-not-B is the human P1/P2-vs-P3 test, with critical delay Δ* = log(H₀/(n_A δ))/log(1/ρ), which is finite for any leaky hold. Surprise drives storage; relevance drives the hold |
| 2026-12-10 | 5. Psychophysics | Phase A: 4 topic files plus paradigms, laws (full derivations), map; 8 public-domain raw texts (Weber 1846, Fechner ×2, Peirce & Jastrow 1885, Fullerton & Cattell, Titchener, Helmholtz v3, Thurstone 1927). Phase B: 12 principles, 8 benchmarks, 5 dissociations, mapping, and **spec PSY-R** (an SDT, meta-d′, DDM readout layer with smoke tests S1–S4). Find: Peirce & Jastrow show 62% correct at zero confidence, and confidence ∝ log-odds |
| 2026-12-10 | 6. Comparative cognition | Phase A: 4 topic files plus paradigms, laws, map; 7 public-domain raw texts (Darwin 1871, Romanes, Lubbock, Lloyd Morgan, Jennings, Washburn, Thorndike 1911). Phase B: a capacity × minimal-mechanism table, 10 principles, 6 benchmarks, 4 dissociations, mapping, and **spec CHS** (a ring-attractor continuous slot with standalone smoke tests). Finding: the insect central complex is a tens-of-neurons existence proof of P3-style holding; storage and presence are separate across phyla |
| 2026-12-10 | 7. Cognitive science | Phase A: 3 topic files plus paradigms, laws, map; 2 public-domain raw texts (Boole 1854, Hume 1739). Phase B: 12 principles, 7 benchmarks (a systematicity family), 4 dissociations, mapping, and **spec VSA-slot** (bind–hold–cleanup with standalone smoke tests). Finding: every mature architecture (ACT-R, Soar, GWT, Spaun) separates a buffered present from an activation-graded store; ACT-R buffers are prior art for slots; P1 is an instance of the VSA/TPR capacity law |
| 2026-12-10 | 8. Affective | Phase A: 3 topic files plus paradigms, laws, map; 4 public-domain raw texts (Darwin 1872, James 1884 / Lange in Dunlap 1922, Cannon 1915, Pavlov 1928). Phase B: 12 principles, a neuromodulator → Nagare map, 6 benchmarks, 4 dissociations, mapping, and **spec VoH-ρ** (value-of-holding relevance head + modulator split + smoke tests). Answer to the roadmap question: ρ = learned value of holding (EVC / PBWM); surprise → storage, value → hold, context change → release |
| 2026-12-10 | 9. Psycholinguistics | Phase A: 2 topic files plus paradigms, laws, map; 5 public-domain raw texts (Saussure 1916 FR via Wikisource, Sapir 1921, Jespersen 1922, Huey 1908, Bloomfield 1914). Phase B: 10 principles, 6 benchmarks, 3 dissociations, mapping, and **spec SG-G4** (a synthetic-grammar holding suite with smoke tests). Find: Saussure's in praesentia vs in absentia = presence vs storage; Quantz's eye–voice span of 5.4 words is a measured held buffer |
| 2026-12-10 | 10. Computational psychiatry | Phase A: 2 topic files plus paradigms, laws, map; 4 public-domain raw texts (Burton 1621, Bleuler 1911 DE, Kraepelin 1919 and 1921). Phase B: a regime map FM1–FM10, 6 principles, 7 benchmarks, 4 dissociations, mapping, and **spec HPM-RS** (a standalone regime simulator with smoke tests). Finding: Kraepelin's mania = an over-open gate ('each striking sense-stimulus obtrudes'), rumination = a stuck latch, Spaltung = integration failure; every HPM parameter fails in two directions |
| 2026-12-10 | 11. Phenomenology | Phase A: 1 topic file plus paradigms, laws, map; Husserl *Ideen I* (1922 ed., DE) downloaded; James, Augustine and Bergson reused from philosophy/raw. Phase B: 7 principles + the formal structure P_t = (impression, retention, protention, slots), 5 benchmarks, 3 dissociations, mapping, and **spec RPB** (retention–protention buffer with smoke tests). Link: NB1 showed RDM-01 has no retention; the RPB is the minimal fix |
| 2026-12-10 | Later: evolutionary + embodied | evolutionary/: Parker 1919 + Herrick 1926 [V]; spec EL (elaboration ladder = the build order for HP arms). embodied/: Dewey 1896 'a circuit, not an arc' [V]; spec CL (closed-loop env harness). Backfilled ai/spec.md for items 1–4 (CWM, OBE, LPH, CUR); smoke-test index brain/SPECS.md |
| 2026-12-10 | Final consolidation | `UNDERLYING-ANALYSIS.md` (the bounded-present problem; 5 math cores; one machine; hold–update tradeoff proved + checked), `SYNTHESIS.md` (verdicts: H1 revise, H2 split, H3–H4 confirm, H5 refine; P1/P3 qualify), revisions appended to the concept and HP-D docs |
