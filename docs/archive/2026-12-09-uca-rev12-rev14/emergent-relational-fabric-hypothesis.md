# Emergent Relational Fabric Hypothesis (working theory)

Status: **working theory, above the architecture revisions.** Date: 2026-12-09. Revisions 11, 12, 12.5 and 13 are candidate machinery for testing it. A result against a mechanism (for example "rotation is unnecessary for delayed recall") is a result about that mechanism, not about this theory, and the reverse also holds: the theory gains no support from a mechanism working on a low-level task.

## Statement

> Intelligence arises through the self-organization of interacting computational activities within a shared dynamical medium. Relationships between activities produce collective representations that can persist, interact and develop across spatial, temporal and organizational scales. Higher-order cognition emerges when these collective representations come to represent and regulate other patterns of activity, including the activity and organization of the system itself. A functional understanding of self may therefore develop through recursive relational organization, not through an explicitly programmed representation of identity. Geometric relationships, resonance, synchronization and structural plasticity are candidate mechanisms whose contributions must each be established by experiment.

## Layers of the claim

| Layer | Role | Current artifact |
|---|---|---|
| Theory | higher-order intelligence emerges from shared relational organization | this document |
| Fabric | medium for testing it | rev12.5 / rev13 fabric |
| Substrate | candidate low-level math | rev13 geometric primitive |
| Coordination mechanism | resonance, synchrony, relational coupling | untested beyond relative-orientation readout |
| Experiments | foundational capabilities | rev12 smoke, rev12.5 dry run, rev13 geometry experiment |

## Two cautions that keep the theory testable

1. **Relational features are not new information by themselves.** $Q=ZZ^\dagger$ is a deterministic function of $Z$; reading it out adds convenience (rotation invariance), not content. The theory's claim begins only when relational or collective quantities **feed back** and change future activity: $Z_{t+1}=F_\Theta(Z_t,G_t,u_t,s_t)$ with $s_t=\Phi(Z_{\le t},G_t)$. A test must show that the feedback path causally matters (ablate it, retrain, compare), not only that $s_t$ can be decoded.
2. **Decodability is not representation.** A linear probe that finds "self" or "context" in the state shows the information is present, not that the system uses it. Every higher-order claim needs an intervention: perturb the candidate representation and show the predicted change in behavior, against size-matched random perturbations.

## Long-term hypotheses (not in any current training code)

| | Claim | Minimum operational test |
|---|---|---|
| H8 cross-scale integration | distributed activity forms collective representations that integrate information across functional and temporal scopes | a task needing information from two timescales or two input streams; ablating the collective pattern (not individual units) removes the ability |
| H9 recursive representation | the substrate forms internal representations that predict and regulate its own activity | the system predicts its own future state or error better than an external probe trained on inputs alone; disrupting that prediction harms control |
| H10 emergent functional self-model | without a self-model module or self-supervision, the substrate represents its own state, capabilities and relation to the environment, and this causally improves behavior | distinguishes self-caused from externally caused state changes; calibrated uncertainty about its own success; both degrade under targeted ablation and the degradation hurts task performance |

None of these is evidence of consciousness; they are measurable aspects of a functional self-model.

## Order of work

Bottom-up and evidence-gated: geometric memory and transformation (current) → collective relational computation → emergent functional organization (rev12.5 Stage 3) → cross-scale integration (H8) → recursive representation (H9) → functional self-model (H10). Each level is attempted only after the one below shows a causal effect.

## Circular causality: the mechanism the theory needs

Synergetics (Haken 1996, *Principles of Brain Functioning*; Haken 2006, "Synergetics of brain function", *Int. J. Psychophysiol.* 60:110–124) gives the term for the feedback in caution 1: interacting parts produce **order parameters** (collective variables), and those variables constrain the parts that produce them. The collective variable need not be a separate controller; it can be organization already present in the dynamics. The theory, restated in these terms: *the fabric develops order parameters that become computationally consequential, and at the top of the hierarchy some of them describe the fabric itself.*

## Formalizing the implied space

**Structural space.** Connectivity implies a basis of collective modes. For a symmetric weighted adjacency $A$, $L=D-A$ and $Lv_k=\lambda_kv_k$ (connectome harmonics: Atasoy, Donnelly & Pearson, *Nat. Commun.* 2016, which used a symmetric graph Laplacian on a cortical-mesh-plus-tractography graph). *Correction:* the fabric's coupling $C$ is complex and non-symmetric, so the plain Laplacian does not apply. Use the Laplacian of $|C|+|C|^\top$ for the topology alone, or the connection Laplacian of the Hermitian part $(C+C^\dagger)/2$ to keep the coupling's phase (Singer & Wu 2012). The magnetic Laplacian (Fanuel et al., *Phys. Rev. E* 2017; Zhang et al., MagNet, NeurIPS 2021) encodes edge *direction* as a phase on a real graph, and so does not apply to an already-complex $C$. The rotational (anti-Hermitian) part is lost either way, so dynamical modes come from the Jacobian or DMD (research/03). Structural modes describe what activity is *possible*; they do not show it occurs.

**Dynamical space.** Candidate collective variables $q_k(t)=\Phi_k(Z_t)$ (projections onto structural modes, DMD/Koopman modes, or learned coarse-grainings). The key test is **approximate autonomy** (related to causal emergence and causal or computational closure: Hoel et al. 2013; Rosas et al. 2020; Rosas et al. 2024; and dynamical independence, Barnett & Seth 2023): $q_{t+1}\approx H(q_t,u_t)$. Operationally, predict $q_{t+1}$ from $(q_t,u_t)$ alone and compare against (a) the same predictor on an equal number of random projections of $Z$, and (b) prediction from the full $Z_t$. A real higher-level description predicts nearly as well as (b) and clearly better than (a). Add persistence, input-only, PCA and DMD baselines, use the same predictor class for every candidate, and score held-out skill over persistence at several horizons (research/03).

**Recursion.** $r_t=\Psi(q_{1,t},\dots,q_{m,t})$, the same test one level up. The hierarchy is discovered in the dynamics, not built as layers.

## Counterevidence to take seriously

Coherence can be a **consequence** of communication rather than its cause (Schneider et al., "A mechanism for inter-areal coherence through communication based on connectivity and oscillatory power", *Neuron* 109:4050–4067, 2021: coherence follows from sender power and phase-locking plus connectivity). So synchronized or resonant activity in the fabric is not, on its own, evidence that synchrony computes anything. Any resonance claim needs an ablation that disrupts synchrony while keeping communication (coupling strength, input) intact, and that shows a loss of function.

## Emergent-scale experiment program (analysis-first, no new architecture)

| Experiment | Question | Pass looks like |
|---|---|---|
| collective mode discovery | do stable distributed patterns recur across inputs? | modes reproducible across seeds and better than shuffled-time controls |
| dynamical coarse-graining | do collective variables have their own dynamics? | the autonomy test above passes |
| cross-scale intervention | do collective patterns cause behavior? | perturbing a mode (not matched random directions) changes output as predicted |
| emergent context | does global state regulate local processing without a controller? | the same local input gives different, context-correct processing; ablating the collective pattern removes it |
| internal prediction (H9) | does the fabric represent its own future? | beats an input-only probe at predicting its own next state or error |
| self/other distinction (H10) | can it tell internal changes from external ones? | in a control task with occasional rewiring of its own coupling vs perturbation of the environment, it compensates differently, with no "self" label ever given |
| capability adaptation (H10) | does it notice and compensate for loss of its own resources? | after silencing units, behavior adapts faster than a retrained-from-scratch control |
| resonance ablation | does synchrony integrate information? | per the counterevidence rule above |

The self/other experiment is the cleanest first step toward H10: it needs no self-model module and no self-supervision, only an environment the fabric acts on.

## Endogenous cognition (the third requirement)

The theory now has four requirements: a **fabric** (shared medium), **collective dynamics** (representations interact and organize), **endogenous cognition** (the system's own representations become the source of further computation), and **recursive self-representation** (representations of the process generating them). An internal monologue is one possible *interface* of endogenous cognition, not its foundation. Language may be something the fabric finds useful for manipulating its own representations, not the medium thought requires.

**Correction to the proposed formalism.** Writing $Z_{t+1}=F_\theta(Z_t,G_t,u_t,v_t)$ with $v_t=\Psi_\theta(Z_{\le t},G_t)$ adds nothing architecturally: $\Psi$ folds into $F$, so this is ordinary recurrence. Endogenous cognition is therefore a **functional** property, shown by what extra input-free computation does, never by the presence of a feedback path. Every test compares against ordinary recurrent networks given the same number of input-free steps, so that "more compute" is not mistaken for "thought".

| Experiment | Success criterion (at matched compute) |
|---|---|
| stimulus-free continuation | useful computation continues after input stops |
| latent rehearsal | extra input-free steps before answering improve accuracy more than the same steps do for baselines |
| counterfactual simulation | predicts the consequences of actions not taken: $\widehat Z^{(k)}_{t+h}=F^{(h)}_\theta(Z_t,\widehat a_k)$ |
| internal correction | detects and revises its own wrong intermediate state |
| selective expression | learns when to answer versus keep processing (adaptive halting) |
| learned inner language | internally generated symbolic representations improve reasoning over a latent-only control |
| recursive self-prediction | predicts its own computational behavior (links to H9) |

Reflection differs from recurrence: thousands of recurrent updates need not represent anything about the computation itself. The theory requires some collective patterns to be *about* other collective patterns, which is what the cross-scale intervention tests check.

Precedent: chain-of-thought (linguistic intermediate steps), Quiet-STaR (Zelikman et al. 2024; learned internal rationales), Coconut (Hao et al. 2024; reasoning in continuous latent states fed back into the model), recurrent-depth models (Geiping et al. 2025; extra internal iterations), world models and model-based RL (counterfactual rollouts), predictive processing and active inference. Each supplies a piece; none shows endogenous thought arising in an undifferentiated fabric.

## Precedent and originality (from an outside literature review; citations verified 2026-12-09, see research/01-citation-verification.md)

| Concept | Precedent |
|---|---|
| intelligence through collective activity | extensive (dynamical systems approaches, synergetics) |
| shared resonance as integration | General Resonance Theory (Hunt & Schooler 2019, "The easy part of the hard problem: A resonance theory of consciousness", *Front. Hum. Neurosci.*; explicitly takes panpsychism as its starting point; this theory does not); communication through coherence (Fries 2015) |
| self-organizing harmonic modes linked to world and self models | Integrated World Modeling Theory (Safron 2020, *Front. Artif. Intell.* 3:30; a theory of consciousness, cited here for its mechanism): the closest overall synthesis |
| harmonic representational spaces | connectome harmonics (Atasoy et al., Nature Communications 2016); functional harmonics (Glomb et al., *Cell Reports* 2021) |
| learned self-models | robot self-modeling (Lipson group: Chen et al., *Science Robotics* 2022; Hu, Chen & Lipson, *npj Robotics* 2025). These architectures are *built* to learn a self-model |
| **spontaneous self-modeling in an undifferentiated adaptive relational fabric** | not found in that review or in the verification pass; the nearest framing is Schilling & Krauss 2026 (recursive embodied closure: a framework predicting self-models in closed-loop artificial agents, with no demonstration and no undifferentiated fabric). This is where a contribution would be |

The two 2026 items exist: Hoel (2026), "Quantifying emergent complexity", *Patterns* 7:101472 (Causal Emergence 2.0), and Schilling & Krauss (2026), "Can artificial systems become conscious? Recursive embodied closure as an integrative framework", *Front. Psychol.* 17:1950309 (a framework paper with no experiments). Priority reading: Safron 2020, Haken 2006, Atasoy et al. 2016. Full verification table: research/01.

Refined name: **multiscale emergent cognition through a self-organizing relational dynamical substrate.** Geometry supplies representation, resonance is a candidate coordination mechanism, circular causality supplies higher-order organization, and recursive modeling is a possible route to functional self-understanding.

## Related traditions (conceptual, not evidence)

Dynamical systems approaches to cognition, synergetics, neural field theory, global workspace theory, higher-order theories, predictive processing, enactive cognition, self-organizing systems. The proposed synthesis is that one shared geometric or resonant medium supports increasingly higher-order representations without separate layers.
