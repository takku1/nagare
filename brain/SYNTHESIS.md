# brain/ SYNTHESIS: verdicts on the Held Present claims

Status: **v0.1**, 2026-12-10. This is the roadmap's final consolidation step.

**Related documents:**
- the underlying mathematics is in `UNDERLYING-ANALYSIS.md`;
- the specs and smoke tests are in `SPECS.md`.

This file gives the verdict on each claim of the concept (`docs/archive/2026-12-11-pre-core-nagare/Held-Present-Concept.md`) and of HP-D, against the evidence gathered across the 15 directories.

**Verdict labels:**
- **CONFIRM:** supported, keep;
- **REFINE:** keep, change the wording or mechanism;
- **REVISE:** the claim as written conflicts with evidence;
- **QUALIFY:** holds only under stated conditions;
- **OPEN:** no new evidence.

## 1. The five properties

| Property | Verdict | Evidence (directories) | Change |
|---|---|---|---|
| **H1 Active** (decodable from fast z) | **REVISE** | NB1: wiping z spares recall; Sprint 2: A2 holds through S maintenance writes; neuropsychology NP: decodable ≠ used | define presence *causally*: content conditions computation at t with the query channel clamped (ANALYSIS §2). Location-agnostic: z, slots, or S kept alive by hold writes all qualify. Keep z-decodability as a secondary probe |
| **H2 Available** | **CONFIRM + split** | cognitive psychology, psycholinguistics (multi-use); Gestalt U and Bleuler's Spaltung break *integration* separately from holding (CPD2, CP-6) | split into H2a multi-consumer availability and H2b integration (one resultant). They dissociate |
| **H3 Protected** | **CONFIRM (strongest)** | proof §3.1 + HP-D P1/P3; A-not-B Δ\*; insect CX ring attractor; PBWM; clinical perseveration / distractibility | restate as barrier control (Kramers). Make **release** its own operation with its own policy (Belady / VoH) and its own failure modes (rumination, OCD) |
| **H4 Selected** | **CONFIRM + refine** | HP-D P2; affective VoH; Doya's modulator map; active inference; embodied re-sample cost | relevance := value of holding = value of information − min(retrieve, re-sample cost) − holding cost. Surprise routes to S writes, not to hold |
| **H5 Reflexive** | **REFINE** | neuropsychology (anosognosia; currency tag NP9); psychophysics (meta-d′); phenomenology (longitudinal intentionality, PH6) | the monitor = occupancy + currency + time-since, an estimate of the system's own held d′. Test with meta-d′ / M-ratio (PSY-R) |
| *(new)* **Time structure** | **PROPOSED** | James, Husserl, Augustine; Grush; postdiction | the present includes a retention–protention window R_t distinct from slots. A component, not a sixth property |

## 2. Concept predictions P1–P6

| Prediction | Verdict | Reason |
|---|---|---|
| **P1 Unity** | **QUALIFY** | lesions of the *holding substrate* should degrade everything together. Lesions of *controls* (gate, release, coupling) give specific, dissociable profiles (CPD1, CPD2, the regime map). Restate P1 for substrate lesions only |
| **P2 Composition needs a present** | **CONFIRM** | HP-D P4; developmental order hold → compose; chain(k) |
| **P3 Storage cannot substitute** | **QUALIFY** | true only when retrieval or re-sampling is costly or uncued (embodied EM4). Sprint 2 shows storage *with maintenance writes* can hold: what matters is maintenance, not where it happens (see H1) |
| **P4 Relevance, not surprise** | **CONFIRM** | HP-D P2 (proved); Nagare theory §4.3; affective AF |
| **P5 Monitoring helps only with a present** | **OPEN** | consistent with neuropsychology, but no direct test |
| **P6 Level conditions** | **OPEN** | no new evidence |

## 3. HP-D propositions

| Proposition | Verdict | Addition |
|---|---|---|
| P1 LTI bound | CONFIRM | scalar hold–update form with numerical check (ANALYSIS §3.1) |
| P2 surprise gate bound | CONFIRM | — |
| P3 latch + gate suffices | CONFIRM | generalize to barrier control; tunable depth (CP-4) instead of a perfect latch, since perfect latches risk perseveration |
| P4 composition | CONFIRM | — |
| P5 monitor | CONFIRM | extend the monitor to currency and time-since |

**Additions proposed for HP-D v0.2:**
1. retention buffer R_t (RPB);
2. Belady / VoH release rule;
3. regime map (HPM-RS);
4. commit at the edge of the revision window.

## 4. Strongest cross-discipline principles

These are supported by causal or quantitative evidence from three or more independent disciplines (ANALYSIS §5):
1. **Storage ≠ presence** (cognitive psychology, neuropsychology, comparative cognition, cognitive science, psycholinguistics, phenomenology, evolutionary).
2. **Holding needs a gate** (cognitive psychology, developmental, neuropsychology, comparative cognition, affective, computational psychiatry).
3. **Capacity is counted in compressed chunks** (cognitive psychology, Gestalt, cognitive science, psycholinguistics).
4. **Selection by value** (affective, computational psychiatry, embodied).

## 5. Benchmark suite

The consolidated benchmark suite, in run order, is `SPECS.md`. Its integrating battery is EL (`evolutionary/ai/spec.md`):
- NB1;
- DB1;
- retro-cue G4;
- AB2;
- chain(k);
- LB1;
- the CL environments;
- PSY-R readouts throughout.

## 6. Remaining hand-offs

- **To the Nagare agent:** adding the paradigm-derived tasks to `nagare/rdm/tasks.py`, and every Nagare smoke-test step (S3/S4 rows in `SPECS.md`).
- **To the concept and HP-D docs:** the edits in §1–§3 are recorded as an appended "Revisions from brain/" section in each, pending a v0.2 rewrite.


---

## Revisions from Nagare Sprint 3 probes (2026-12-10)

- **§3.1 numbers corrected.** The hold condition $\lambda^D \ge 1-\varepsilon$ is far stricter than the simulated criterion (sign held at 0.9 accuracy). The correct condition is signal against stationary noise, $\lambda^D \ge 1.28\sqrt{(1-\lambda)/(1+\lambda)}$. The minimum update time is then 17 / 48 / 147 / 472 steps for D = 16 / 64 / 256 / 1024, not 1,399 at D = 64. The claim is qualitatively unchanged (≈ $D^{0.8}$ growth). "Fixed dynamics" should read *linear* time-invariant: nonlinear and plastic systems gate implicitly.
- **§2 storage vs presence needs a third case.** In RDM-01, A2's post-retrieval writes do not store the value. They sparsely re-strengthen the queried association (a pointer), and the item is re-retrieved without a key at use. This is Cowan-style activated storage: it passes the causal presence test while living in S. Evidence and tables: `docs/archive/2026-12-11-pre-core-nagare/Nagare-RDM-01-Development-Report.md` §9.6; theory §4.3.
