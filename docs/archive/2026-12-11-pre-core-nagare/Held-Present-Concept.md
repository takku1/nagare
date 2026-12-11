# The Held Present: one concept for AI, distilled from consciousness science and philosophy of mind

> **A mind-like system is one that keeps a held present: a bounded set of contents that are active, mutually available, protected from new input, selected by relevance, and represented to the system itself. Inference brings content in; slower state records what the present learns and shapes the next inference.**

Status: **concept v0.1, an architectural principle with tests, not a theory of consciousness.** Date: 2026-12-10. Consolidates `brain/consciousness/` (science and math), `brain/philosophy/` (12 argument maps and synthesis) and `Nagare-Organizational-Indicators-Framework.md` (OIF), and connects to `Nagare-RDM-Theory.md`. Labels: [DERIVED] · [DEV] · [PRED] · [SPEC].

**Adopted into the theory (2026-12-10).** The parts that survived contact with RDM-01 data now live in `Nagare-RDM-Theory.md`: the hold criterion as a measurement and uniform slowness failing it (§8.5); surprise gates shutting out holding writes, with learning writes and holding writes as two purposes of one law (§4.3); composition depending on holding as a prediction (§8.5); and "must held content be active?" (§11, question 7). **Correction:** the claim below that RDM-01 "has storage, not presence" and that re-stored content (remedy a) cannot hold predates Sprint 2. Trained A2 holds the retrieved value by rewriting it into $S$ and re-reading it at use (development report §9). The consciousness and philosophy mappings, the monitor (H5) and the AI architecture table are kept here as background and were not adopted.

**Formal version:** `Held-Present-Discrete-Design.md` (HP-D v0.1: the discrete machine, five propositions with proofs, numerical checks).

**Non-claim.** The held present is a functional organization that every major theory of consciousness and most of the philosophical canon point at. Whether having one involves experience is not addressed and cannot be settled by any test below.

---

## 1. The concept

Every source in the corpus, read for mechanism, describes one piece of the same structure:

```
                    relevance / precision (selects)
                              │
   input ──inference──►  ┌────▼─────────────────┐  ──acts on──► output
   (shadows)             │      HELD PRESENT     │
                         │ active · available ·  │ ◄─── monitor (represents
   slower state ─prior──►│ protected · selected  │       the present to itself,
   (memory, context)     └────┬─────────────────┘       and regulates it)
        ▲                     │
        └──── write (gated by surprise and relevance) ────┘
```

- **Inference** fills the present from input and priors (Plato, Kant, predictive processing).
- **The present** holds what matters active, together, and safe from new input until released (Kant's reproduction, James's specious present, GNWT's sustained state, RPT/IIT's sustained posterior activity).
- **Writing** records what the present learned into slower state, by association refined by prediction (Locke, Hume, James's habit, the delta rule).
- **Slower state** returns as priors and context for the next inference (Bergson's memory entering perception, Nagare's read-back).
- **The monitor** is a representation of the present inside the system that regulates entry, holding and release (Spinoza, Locke's reflection, HOT, AST). There is no separate self beyond this variable (Hume, Nietzsche, Russell).

The single claim: **these are not five mechanisms but five properties of one structure, the held present, and its loop with slower state.** §7 states the test that would show it is only a list.

## 2. The five properties

Let the system be $X_{t+1} = \mathcal F_\theta(X_t, u_t)$ with fast state $z_t$, slower state $S_t$ and regulatory state $m_t$ (OIF §1). A **content** $c$ is something the task needs (an item, a binding, an intermediate result), read by a fixed linear probe $v_c$ trained on episodes where $c$ is never queried (OIF §6, the no-report condition).

| # | Property | Definition | Measure | OIF |
|---|---|---|---|---|
| **H1** | **Active** | $c$ is decodable from fast state $z_t$, not only from slower state | no-report probe accuracy on $z_t$ vs on $S_t$ | content protocol |
| **H2** | **Available** | $c$ conditions at least two different downstream computations from the same state, and the held contents can interact (one can change how another is used) | multi-consumer test; integration margin among held contents | G1, G2, I1 |
| **H3** | **Protected** | $c$ persists through irrelevant input, and can still be released on purpose | hold half-life $\tau_{\text{hold}}$ under distractors; release test | G4, G5 |
| **H4** | **Selected** | entry and protection depend on relevance (future use), not only on salience or surprise | gate–utility correlation; relevance-vs-surprise dissociation | P3, P4, G3 |
| **H5** | **Reflexive** | a variable in $z$ represents which contents are held (and how reliably), and that variable causally regulates entry, holding or release | monitor decodability + clamp intervention | H1–H3, S1–S2 |

### 2.1 The hold criterion (H3 made exact)

For a held content with readout $v_c$, over a window $[t, t+k]$:

$$\underbrace{\big|v_c^\top (z_{t+k} - z_t)\big| \le \delta_p}_{\text{persistence}} \qquad \underbrace{\Big\lVert v_c^\top \tfrac{\partial z_{t+k}}{\partial u_{t+j}} \Big\rVert \le \delta_u \;\; \forall\, u_{t+j} \text{ irrelevant}}_{\text{protection}} \qquad \underbrace{\Big\lVert v_c^\top \tfrac{\partial z_{t+k}}{\partial u_{t+j}} \Big\rVert \ge \gamma \;\; \text{for a release cue}}_{\text{releasability}}$$

Persistence alone is a stuck latch; protection alone is deafness. A held present needs all three, and the gap between "irrelevant" and "release" inputs has to be computed by the system itself (H4). In the plastic-kernel vocabulary of the RDM theory (§1.1): along held directions the fast-state kernel concentrates and becomes insensitive to irrelevant input, while staying sensitive to the release cue and free in the other directions.

**Consequence [DERIVED].** Uniform slowness cannot satisfy the criterion. A unit with a long time constant persists, but it integrates every input equally, so protection fails and distinct contents blur together. Holding must be **content-selective and gated**. (This matches the failed slow-unit arm in RDM-01 [DEV]: a quarter slow units, 0.54; all slow, binding collapses to 0.07.)

### 2.2 Breadth and unity

- **Breadth** $B = (\text{number of contents held at once}) \times (\tau_{\text{hold}})$: the size of the present, James's "saddle-back". Measured by a capacity curve on $z$: $MC(k) = r^2(u_{t-k}, \hat u_{t-k})$ from a linear readout of $z_t$, and by multi-item hold tests.
- **Unity** $U$: integration margin among held contents (OIF I1 restricted to the held subspace). High unity means held contents form one interacting whole (Kant's apperception); low unity means parallel, independent buffers.

## 3. The loop: four laws

Written as one loop over three timescales. Each line is a candidate form; the principle is what stays fixed.

$$\textbf{infer:}\qquad z_{t+1} = \Phi\big(z_t,\; u_t;\; W + S_t,\; m_t\big)$$

$$\textbf{hold:}\qquad \Pi_{P_t}\, z_{t+1} \approx \Pi_{P_t}\, z_t \quad\text{unless } g^{\text{rel}}_t > \theta \text{ (entry/release)}$$

$$\textbf{write:}\qquad S_{t+1} = \lambda \odot S_t + \frac{\eta(m_t)}{1 + \lVert z_{\mathcal N}\rVert^2}\, \varepsilon_t z_t^\top, \qquad \varepsilon_t = d_t - \widehat{d}_t$$

$$\textbf{regulate:}\qquad m_t = \mu\big(\varepsilon_t^2,\; g^{\text{rel}}_t,\; q_t\big), \qquad q_t = \Psi(z_t) \;\;\text{(monitor)}$$

- $P_t$ is the held subspace: not a module, but the directions along which the fast dynamics are currently near-neutral (eigenvalues of the local Jacobian near 1) and input-insensitive. Mechanistically: a gated continuous attractor, or a gated set of discrete attractors.
- $g^{\text{rel}}_t$ is a relevance signal: what the current state predicts will be needed. It is distinct from surprise $\varepsilon_t$. Open question 2 of the RDM theory (is surprise the right write signal?) becomes, here, the claim that **entry to the present needs relevance, and writing to slow state can use surprise**.
- The monitor $q_t$ closes the reflexive loop. It is the only "self" in the system.

The write and infer lines are RDM-01 as it stands (theory §4.1–§4.2). The hold and regulate lines are what the concept adds.

## 4. How everything reduces to it

### 4.1 Theories of consciousness → properties of the held present

| Theory | Its central claim, restated | Property |
|---|---|---|
| RPT | content becomes conscious when recurrence sustains it in sensory cortex | H1 + H3 (active, sustained by recurrence) |
| GNWT | conscious content wins a limited workspace, ignites, is sustained and broadcast | H2 (broadcast), H3 (sustained), H4 (competition, limited breadth) |
| IIT | experience is maximal integrated, differentiated causal structure | unity $U$ and differentiation of the present |
| PP | conscious content is the brain's best hypothesis, weighted by precision | inference fills the present; precision = H4 |
| HOT / PRM | a state is conscious when represented by a higher-order state | H5 |
| AST | awareness is a model of attention used to control it | H5 (monitor that regulates selection) |
| Dynamic core / TTC / criticality | a rich, integrated, near-critical repertoire | the level-of-state conditions under which a present can form (§5) |

Each theory is right about one property and over-claims when it treats that property as the whole. The COGITATE result (`brain/consciousness/04-empirical/02`) fits this reading: sustained posterior content (H1/H3) was found, prefrontal broadcast of full content (H2 as GNWT states it) was limited, and posterior synchrony as IIT predicted (one form of $U$) was not found. Different properties, partly dissociable, measured by different predictions.

### 4.2 Philosophy → properties of the held present

| Mechanism (philosophy `synthesis.md`) | Authors | Role in the concept |
|---|---|---|
| M1 association refined by prediction | Locke, Hume, James, Bergson | the **write** law |
| M2 holding the earlier while the later arrives | Kant (reproduction), James (specious present), Bergson | **H3** and breadth $B$ |
| M3 unity | Aristotle (common sense), Descartes, Kant (apperception), James | **H2** and unity $U$ |
| M4 the mind's object is its own state | Spinoza, Locke (reflection), Descartes | **H5** |
| M5 no central self | Hume, Nietzsche, Russell, Mach | the self is the monitor variable $q_t$, not an agent |
| M6 perception is selection and inference | Plato, Kant, Bergson, Leibniz | **infer** + **H4** |

### 4.3 Storage vs presence: the one distinction everything turns on

Across all three corpora the deepest split is between content that is **stored** (it can be recovered later) and content that is **present** (it is active, together, and usable now):

| Domain | Stored | Present |
|---|---|---|
| Neuroscience | activity-silent synaptic memory (Mongillo et al. 2008) | sustained, integrated activity |
| Consciousness science | preconscious, NCC-prerequisites | conscious access (A), ignited content |
| Philosophy | Locke's and Hume's memory; Aristotle's first actuality; Bergson's pure memory | Kant's reproduction, James's specious present; second actuality |
| AI | weights, KV cache, fast-weight matrices | the active state the next computation runs on |
| Nagare RDM-01 | $S$: works [DEV] | $z$ under distraction: fails [DEV] |

The concept's claim is that the present, not storage, is the organizing structure of mind-like processing, and that storage is the present's trace.

## 5. Level and content

- **Level** (how capable the system is of having a present at all) is the set of state conditions under which H1–H5 can be satisfied: integration and differentiation of the dynamics, near-critical regime, intact write and regulation. Measured by the OIF calibration protocol (C0–C7, PCI analogue): disrupted configurations (no write, constant modulators, subcritical, saturated) should all lose the ability to form a present.
- **Content** is what is in the present at a time, measured by the no-report probes.

Disorders of consciousness map onto this cleanly: covert awareness is a present without output; anesthesia is loss of the conditions; ketamine and dreaming are a present disconnected from input (`brain/consciousness/04-empirical/03`).

## 6. AI architectures, read through the concept

An architectural reading, not measurements. Each cell says what the design provides by construction; "learnable" means the architecture permits the property, but whether training produces it is empirical.

| Architecture | H1 active | H2 available | H3 protected | H4 selected | H5 reflexive |
|---|---|---|---|---|---|
| Transformer / LLM (single pass) | per-token residual stream, recomputed each token | strong: attention broadcasts across positions | none in the active state; persistence lives in the context (storage), re-read each step | learnable through attention weights | not built in; confidence partly decodable (calibration studies) |
| Transformer + chain-of-thought | partly, by writing the present into tokens | strong | through external text, not internal dynamics | learnable | weak |
| Gated RNN / LSTM / GRU | yes | weak: one vector, little structure | gates can protect cells; learnable | learnable via gates | not built in |
| State-space / linear recurrent models | yes | weak to moderate | decay set by fixed or input-dependent rates; uniform slowness risk (§2.1) | input-dependent gating in some variants | no |
| Fast-weight / DeltaNet | readout is active | moderate | storage is protected (matrix); active state is not | learnable write gate | no |
| Memory-augmented (NTM, DNC) | controller state | via read heads | external memory protected; controller state is not | learned addressing | no |
| Global-workspace modular nets (Goyal et al. 2022) | yes | yes, by construction | limited | competition for the workspace | no |
| **Nagare RDM-01** | yes | local graph; untested | **storage protected [DEV]; presence fails [DEV]** | surprise gate, not relevance | no (Stage 07) |

The pattern: modern AI systems are excellent at **storage** (weights, context, fast weights) and **availability** (attention), and weak at **protected active holding with relevance-gated entry** and at **reflexive regulation**. Transformers in effect re-derive their present from storage at every step. Whether that is a limitation or an equivalent route is one of the questions the concept makes testable (§7, P3).

## 7. Predictions and falsifiers

The concept stands or falls on whether the five properties behave as one structure.

| ID | Prediction [PRED] | Falsified by |
|---|---|---|
| **P1 Unity of the structure** | lesioning the holding mechanism degrades H1, H2 (multi-consumer use of held items), H3 and H5 together, while storage survives | properties dissociate cleanly under lesion: then the held present is a list of features, not one structure |
| **P2 Composition needs a present** | multi-step composition (chain(k)) is bounded by breadth: accuracy falls once $k$ exceeds what can be held, and improving H3 improves chain(k) without other changes | improving H3 leaves chain(k) unchanged, or chain(k) succeeds with no measurable present |
| **P3 Storage cannot substitute (at matched compute)** | at matched parameters and steps, a system that must re-retrieve from storage at every step loses to one that holds, on tasks with distraction between retrieval and use | a storage-only system (re-reading context or $S$ each step) matches the holding system on G4 and chain tasks |
| **P4 Relevance, not surprise, gates entry** | the systems that pass H3 have entry gates that track future use (H4); surprise-only gates fail when the needed item is predictable | a surprise-only gate passes H3 on tasks with predictable but needed items |
| **P5 Monitoring helps only with a present** | adding a monitor (H5) improves calibration and control only once H3 holds | monitoring gains appear in systems without H3 |
| **P6 Level conditions** | every calibration disruption (OIF C1–C7) that abolishes task competence also abolishes H1–H3 | a disruption kills H1–H3 but spares competence (the present is not needed), or the reverse |

P1 mirrors the RDM theory's reduction test (§8.3). P2 is the sharpest for current work: it predicts that Nagare's composition failure (chain(4) 0.52–0.61 [DEV]) is downstream of its holding failure, not a separate problem.

## 8. Design requirements (building a held present)

For anyone building an AI system with this organization, independent of substrate:

1. **R1 Neutral directions in the active dynamics.** Provide fast-state dynamics that can become near-neutral (eigenvalues ≈ 1) along content directions: continuous or discrete attractors in the active state, not only in storage.
2. **R2 Gated entry and release.** Entry into those directions is gated by a relevance signal and released by a cue; otherwise the attractor is a stuck latch (§2.1).
3. **R3 Selective protection.** Irrelevant input must be attenuated *along held directions only* (input-gain modulation per direction, precision weighting), not slowed globally.
4. **R4 Integration among held contents.** Held contents share a substrate in which they can interact (graph with short paths, or attention among held slots), so the present is one whole, not parallel buffers.
5. **R5 A monitor in the loop.** A low-dimensional readout of what is held and how reliably, feeding the gates, trained only through its effect on behaviour.
6. **R6 Trace writing.** The present writes its outcomes into slower state (association refined by prediction), and slower state returns as priors. This is the loop that turns a present into a learner.

Requirements 1–3 together are the stability–plasticity dilemma moved from synapses into activity: the active state must be stable for what is held and plastic for everything else.

## 9. Nagare instantiation

The concept reframes the roadmap: **Stage 02 is building the present.** Stages 01 (storage) and the write law are in place [DEV]. Stage 03 (composition) is predicted to depend on Stage 02 (P2). Stage 07 (reflexive) is H5.

### 9.1 The three Stage 02 remedies against the five properties

| Remedy (theory §12) | H1 | H2 | H3 | H4 | Verdict from the concept [PRED] |
|---|---|---|---|---|---|
| (a) retrieval as a write | no: re-stores into $S$, so the content is stored, not present | — | protects storage only | needs a non-surprise write signal | yields storage again; passes G4 only if the content is re-read at use, so it tests P3 rather than building a present |
| (b) attractor holding | yes | depends on the graph | persistence yes; protection and release not guaranteed | no | gives presence but risks a stuck latch (§2.1) |
| (c) relevance modulation | — | — | protection, if the gate also scales input gain | yes | gives selection, not persistence |

**The concept's design prediction: neither (b) nor (c) alone passes; (b) + (c) does.** An attractor in $z$ whose entry and release are gated by a relevance signal, with input gain attenuated along the held direction, is the minimal mechanism satisfying H1, H3 and H4 together. Remedy (a) is still worth running as the storage-only control that P3 needs.

### 9.2 Concrete experiments, cheapest first

1. **Measure the present that exists now** (probes only, existing checkpoints): the memory-capacity curve $MC(k)$ on $z$; no-report probes for the retrieved value on $z$ vs $S$ after the query; the hold criterion terms of §2.1 by autograd. Expected [PRED]: long stored window, short active window.
2. **Run (a), (b), (c) and (b + c)** as flags on `Medium`, judged on the before/after-query pair plus the §2.1 criterion, not accuracy alone.
3. **Test P2**: for whichever arm passes G4, rerun chain(4) and chain 1–2 → 4 with no other change.
4. **Test P1**: lesion the holding mechanism of the passing arm and check whether H1, H2, H3 fall together while binding (storage) survives.

## 10. What the concept does not do

- It does not explain experience. It names the functional organization that theories of consciousness converge on; the hard problem and the strong reading of Leibniz's mill (`brain/philosophy/maps/06`) are untouched.
- It does not rank theories. It assigns each a property, and says the theories conflict mainly where each treats its property as the whole.
- It is not substrate-neutral on IIT's terms: a simulation's physical causal structure is not measured (OIF §4, I).
- The equations of §3 are candidates. If the hold law is better written another way (an energy function, a gating network, attention over slots), the concept is unchanged as long as H1–H5 and the predictions of §7 stay testable.

## 11. Glossary

| Term | Meaning here | Nearest source terms |
|---|---|---|
| held present | bounded set of active, available, protected, selected, self-represented contents | specious present (James), workspace (Baars), reproduction (Kant), access consciousness (Block) |
| storage | content recoverable later but not active | activity-silent memory, first actuality (Aristotle), pure memory (Bergson) |
| write | recording the present's outcomes into slower state | association (Hume), habit (James), delta rule |
| breadth $B$ | contents × hold time | span of consciousness (Wundt), working-memory capacity |
| unity $U$ | integration among held contents | unity of apperception (Kant), integration (IIT) |
| monitor $q_t$ | representation of the present that regulates it | reflection (Locke), higher-order state (HOT), attention schema (AST), idea of the body (Spinoza) |
| relevance $g^{\text{rel}}$ | predicted future use of a content | precision (PP), task relevance, utility |

---

## Revisions from brain/ (2026-12-10, pending v0.2)

**Source:** verdicts in `brain/SYNTHESIS.md`; mathematics in `brain/UNDERLYING-ANALYSIS.md`.

**Properties:**
- **H1** is REVISED to a causal definition: content conditions computation with the query clamped, wherever it lives (z, slots, or S kept by hold writes).
- **H2** is split into H2a (multi-consumer availability) and H2b (integration).
- **H3** is restated as barrier control, with release as its own operation and policy.
- **H4** relevance is defined as value of holding (value of information net of retrieve, re-sample and holding costs).
- **H5** monitor = occupancy + currency + time-since.
- **Proposed component:** a retention–protention window.

**Predictions:**
- **P1** is QUALIFIED to substrate lesions only.
- **P3** is QUALIFIED to costly or uncued retrieval.
