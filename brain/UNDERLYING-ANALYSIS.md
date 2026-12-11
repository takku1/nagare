# The underlying structure: what all of brain/ is about

Status: **v0.1 analysis**, 2026-12-10.

**Scope.** This document cuts across the 15 discipline directories, the Held Present concept and HP-D. It states the one problem underneath them, the few pieces of mathematics that recur in every discipline, and the single machine those pieces add up to.

**Proof status:**
- one central claim (§3.1) is proved here and checked numerically (`analysis/hold_update_tradeoff.py`);
- the rest are standard results, cited, or flagged [CONJ].

**Notation.** λ is a decay or contraction factor; ρ is *relevance* (as in HP-D §3). HP-D also writes ρ for the hold contraction, and DP / the A-not-B formula write ρ for decay; read those as λ.

---

## 0. The answer in one paragraph

Every directory in `brain/` studies one problem: **the bounded present**. An agent acts now, but what it should do depends on things that happened before and are no longer in its input. It therefore has to *carry* part of the past forward. It can carry it in two ways:
- **storage:** a slow, cue-addressed record that must be retrieved;
- **presence:** a small, actively maintained state that drives computation at every step without being asked.

Presence is expensive and limited, so the agent must decide **what enters, how long it stays, when it leaves, and how it is read out**. Five pieces of mathematics govern those decisions. Every discipline is looking at one or more of them:
1. the **hold–update dilemma**, solved by gating;
2. **interference and capacity**, solved by compression;
3. **selection by value**, not by surprise;
4. **noisy readout**, governed by signal detection;
5. **time structure**, the present as a window.

Disorders, development, evolution and phenomenology are, respectively:
- that machine's **failure regimes**;
- its **assembly order**;
- its **construction history**;
- its **view from the inside**.

---

## 1. The problem, stated formally

**Setting.** An agent interacts with a partially observed world: latent state s_t, observation x_t, action a_t, reward r_t. The optimal policy depends on the whole history h_t = (x_{≤t}, a_{<t}), but the agent can only keep a bounded internal state.

**The bounded-present problem.** Find an online encoder

$$M_t = F(M_{t-1}, x_t, a_{t-1})$$

that maximizes expected return minus the cost of what it keeps:

$$\max_{F,\pi}\; \mathbb{E}\Big[\sum_t \gamma^t r_t\Big] \;-\; \beta\, \mathcal{C}(M)$$

Equivalently, in information terms, the predictive information bottleneck (Bialek, Nemenman & Tishby 2001; Tishby et al. 1999):

$$\min_{F}\; I(M_t ; X_{\le t}) \;-\; \beta\, I(M_t ; Y_{>t})$$

where Y is whatever in the future matters (rewards, needed answers). **The agent should keep the least past that predicts the most relevant future.** The recursive constraint matters: M_t must be computable from M_{t−1} and x_t alone. Information not carried at t is gone unless it can be re-acquired.

**Re-acquisition has two routes**, which is why there are two memory kinds:
- **retrieve** from storage, when a cue is available and retrieval succeeds;
- **re-sample** the world, when the world still holds the information (Dewey; the embodied directory).

**Presence** (holding it in M) is needed exactly when neither is cheap or possible.

---

## 2. Storage vs presence, defined

Split the carried state as M_t = (S_t, H_t):

| | Storage S | Presence H |
|---|---|---|
| What it is | parameters of a cue-addressed map (fast weights, synapses) | the state vector that enters the update at every step |
| Access | read(S, key) needs a key at use time | no key: H is an argument of F at every step |
| Write rule | surprise- or error-gated delta: S ← S + η m (v − S k) kᵀ | gated load or hold (§3.1) |
| Capacity | large, ∝ d² for matrices; superposition interference | small, K slots; each slot is costly |
| Causal mark | lesioning the S write abolishes later recall (NB1: 0.93 → 0.15) | wiping H changes behaviour *now*. Wiping z in RDM-01 spared recall (0.92), so RDM-01 holds in S, not in z |

**The defining test** (from neuropsychology, made formal): content c is *present* at t iff the computation at t depends on c without a key that names c. That is, ∂F/∂c ≠ 0 with the query channel clamped. Content is *stored* iff it can be brought back by a key but does not otherwise affect F.

This is Saussure's *in praesentia* vs *in absentia*, Husserl's retention vs reproduction, and James's primary vs secondary memory. The same cut appears in mushroom body vs central complex (insects), hippocampus vs PFC (mammals), and ACT-R's declarative memory vs buffers.

---

## 3. The five mathematical cores

### 3.1 The hold–update dilemma, and why a gate is necessary [PROVED here]

**Claim.** No memory with fixed (time-invariant) dynamics can both hold content through long distraction and update it quickly. Holding and updating need *input-dependent* dynamics, which is a gate.

**Scalar proof.** Take x_{t+1} = λ x_t + (1−λ) u_t with fixed λ ∈ [0,1).
- **Hold:** keep a stored value through D distractor steps with fidelity at least 1 − ε. The trace of the stored value is λ^D, so this needs λ^D ≥ 1 − ε.
- **Update:** reach a new value within T steps to error ε. This needs λ^T ≤ ε.

Taking logs, T ≥ D · ln(1/ε) / ln(1/(1−ε)) ≈ D ln(1/ε)/ε. With D = 64 and ε = 0.1, the update time must be at least 1,399 steps. **Update time grows linearly with the required hold time.**

With a gate (λ_t = 1 while holding, λ_t = 0 when loading), both hold exactly with T = 1. The multivariate form for an LTI system with an affine readout is HP-D P1.

**Numerical check** (`analysis/hold_update_tradeoff.py`; D = 64, T = 4, 4,000 trials):

| fixed λ | hold accuracy | update accuracy |
|---|---|---|
| 0.5 | 0.509 | 1.000 |
| 0.9 | 0.488 | 0.151 |
| 0.97 | 0.877 | 0.000 |
| 0.99 | 1.000 | 0.000 |
| 0.999 | 1.000 | 0.000 |
| **gated (1 hold / 0 load)** | **1.000** | **1.000** |

**The nonlinear version: barrier control.** Physical holding uses attractors. For x in a double-well potential U with noise σ, the mean time before content is lost is

$$\tau_{\text{hold}} \propto \exp(2\Delta U / \sigma^2)$$

(Kramers). So:
- deep wells hold but resist updating;
- shallow wells update but leak.

**A gate is a controller of ΔU**: it raises the barrier to hold and drops it to load or release. This is the single mechanism behind:

| Discipline | Appearance |
|---|---|
| cognitive psychology | PBWM's BG gating of PFC; the stability–flexibility dilemma (Goschke) |
| developmental | the A-not-B critical delay Δ\* = log(H₀/(n_A δ))/log(1/λ); a latch gives Δ\* = ∞ |
| neuropsychology | perseveration (barrier stuck high) vs distractibility (barrier low) after frontal damage |
| computational psychiatry | mania = gate stuck open; rumination / OCD = latch stuck; NMDA hypofunction = shallow wells (Rolls et al.) |
| comparative cognition | the insect central complex ring attractor; continuous wells along a ring (CHS) |
| affective | dopamine as the gating signal; NE as the gain (inverted U) |
| HP-D | P1 (LTI fails), P3 (latch + gate suffices), and the two failed Nagare remedies (uniform leak; surprise latch) |

### 3.2 Interference and capacity, and why presence is small [standard]

Superposing N items in one d-dimensional state, then cleaning up against M candidates, succeeds with error ε only if

$$N \lesssim \frac{d}{2\ln(M/\varepsilon)}$$

(the VSA / TPR capacity law; Plate; Frady et al. 2018). Matrices (S) scale as d²; vectors (H) as d. Presence is the expensive, low-capacity medium. With K separate slots, entry without knowing occupancy overwrites at the birthday rate (HP-D P5). The monitor exists to beat that.

**Compression enlarges effective capacity.** If the input has structure, hold *codewords for groups*, not items. The optimal grouping minimizes description length:

$$\min_{G}\; L(G) + L(X \mid G)$$

This is the Gestalt law of Prägnanz read as MDL (Hochberg; Chater 1996; Feldman). Proximity, similarity and common fate are the priors that make a grouping short. Consequences:
- capacity is counted in chunks (Miller; Cowan K ≈ 4; GB4);
- language reduces holding cost by building constituents early. Dependency-locality cost grows with distance (Gibson), and the eye–voice span is about 5 words (Quantz; Huey);
- binding in VSA (⊛) builds structured codewords.

### 3.3 Selection by value, not surprise [standard decision theory; P2 proved in HP-D]

**What should enter and stay** is a caching problem. Holding item c until use has a value

$$\mathrm{VoH}(c) = p_{\text{use}}(c)\,\big[\Delta V_{\text{if held}} - \min(\text{cost}_{\text{retrieve}},\ \text{cost}_{\text{resample}})\big] \;-\; \kappa\,\mathbb{E}[\text{time to use}]$$

which is the value of information (Howard 1966) net of holding cost.

- **Entry rule:** load c if VoH(c) > the VoH of the weakest held item.
- **Release rule:** when full, evict the item whose next use is furthest away. That is Belady's optimal MIN policy (1966). Under uncertainty, evict the lowest expected VoH.

So the **release** operation has its own optimal policy; it is not a by-product of entry (computational psychiatry CP-3).

**Why surprise is the wrong signal for holding** (HP-D P2; Nagare theory §4.3). Surprise measures how much the input changes beliefs, which is the right signal for *writing storage*. Content that must be held is usually *already predicted* once loaded, so a surprise gate shuts exactly on the writes that maintain it. A surprise-only gate holds the cued item with probability at most 1/V + 1/(D+1).

**The modulator split** follows from these roles. Doya's (2002) reading of neuromodulators as RL parameters gives:
- **surprise** sets the S write gain (ACh / NE-like);
- **value** sets hold and entry (DA-like);
- **unexpected uncertainty** sets release / reset (NE-like);
- **serotonin** sets the time horizon γ, which enters the VoH horizon.

Active inference says the same in other words: expected free energy = pragmatic value + epistemic value. VoH should include an information-gain term.

**The embodied condition.** If re-sampling is cheap, VoH ≈ 0 and nothing should be held ("the world is its own best model"). A fair test of presence must make re-sampling costly (embodied EM4).

### 3.4 Noisy readout: signal detection and accumulation [standard]

What is held is read out through noise. The optimal readout accumulates the log-likelihood ratio:

$$L_t = \sum_{i \le t} \log \frac{p(x_i \mid A)}{p(x_i \mid B)}$$

and stops at a bound. That is the SPRT / drift-diffusion model (Wald; Ratcliff), with the EZ-diffusion closed forms.

- Discrimination is **d′** and bias is **c** (Thurstone 1927; Green & Swets).
- **Confidence** is a monotone function of log odds; Peirce & Jastrow (1885) fitted confidence = c·log(p/(1−p)).
- Metacognition is measured as **meta-d′ / d′**.
- **Weber–Fechner:** a log code is the efficient code when stimulus statistics are scale-invariant (p(s) ∝ 1/s). Encoding density ∝ prior gives a log map (Fechner; Laughlin; Wei & Stocker).
- Scalar timing variability (CV constant) follows the same log representation of time.

This core is the measurement layer (PSY-R). It also says what "holding" means operationally: held content keeps d′ above zero after the delay. The monitor (H5) is the agent's own estimate of that d′.

### 3.5 Time structure: the present is a window [standard filtering; conceptual from phenomenology]

The present is a window, not an instant:
- James: a saddle-back;
- Husserl: impression + retentions of retentions + protention.

In estimation terms, the agent at t keeps a lagged trajectory estimate (Grush):

$$\hat{x}_{t-l:t+k \mid y_{\le t}}$$

- **smoothing** (revise the last l steps) is retention;
- **prediction** (the next k steps) is protention;
- the prediction error ε = x_{t+1} − π_t is the fulfilment signal that drives S writes (§3.3).

A scale-invariant retention buffer is the Laplace / time-cell memory (Shankar & Howard). It is log-compressed in time, the same log as §3.4.

**Commitment rule.** Latch content into H at the edge of the revision window, after postdiction has had its chance (PH5).

---

## 4. The single machine these cores add up to

**State:** M_t = (S_t, R_t, H_t, o_t).
- S_t: storage;
- R_t: retention window;
- H_t: K latched slots;
- o_t: occupancy and currency monitor.

**Dynamics per step:**

| Step | Equation | Core |
|---|---|---|
| retention | R_t = shift(R_{t−1}, E x_t) ∘ fade(λ), smoothed over the last l steps | 3.5 |
| protention | π_t = W_π[R_t, H_t, read(S_t, ·)]; ε_{t+1} = E x_{t+1} − π_t | 3.5 |
| storage write | S_{t+1} = S_t + η · m_surprise(ε) · (v − S k) kᵀ | 3.3 |
| entry | g^k_t = 1[VoH(c) > max(τ, VoH(H^k_t))] for the candidate c at depth l | 3.3 |
| hold | H^k_{t+1} = g^k_t · c + (1 − g^k_t)(1 − r^k_t) · Φ(H^k_t), where Φ is an attractor with barrier ΔU | 3.1 |
| release | r^k_t = 1[VoH(H^k_t) < τ_r or context change > κ] | 3.3 |
| monitor | o_t = (occupied^k, age^k, currency^k) | 3.2 |
| readout | evidence accumulation over [H, R, read(S)] to a bound; confidence from log odds | 3.4 |

**Parameters** θ = (τ, τ_r, κ, ΔU, λ, l, K, η, γ, β). Each has an optimum that depends on the environment, and two failure directions:

| Parameter | Too low | Too high | Where it shows up |
|---|---|---|---|
| entry threshold τ | capture by salience: mania, ADHD | nothing enters: retardation | comp-psych FM1 / FM3 |
| barrier ΔU | leaky holds: NMDA / psychosis | stuck holds: perseveration | FM4 / FM2; developmental Δ\* |
| release threshold τ_r | premature release | rumination, OCD | FM2 / FM10 |
| change threshold κ | resets too often: autism, volatility overestimation | stale holds | FM10; Lawson 2017 |
| precision (gain on ε) | ignores input | over-learns noise | FM5 / FM6 |
| value gain in VoH | anhedonia (salience policy) | — | FM8 |
| coupling (integration) | Spaltung: no single resultant | — | FM7; Gestalt U |

The **inverted U** (Arnsten; Yerkes–Dodson) is the general shape: performance peaks at an intermediate setting of each control.

**Development, evolution and lesions are orderings over the same table:**
- **development** turns controls on in order: hold → select → compose → regulate (curriculum C0–C7);
- **evolution** added them in order: reflex → storage → holding → selection → specification (EL L0–L6);
- **lesions** degrade the newest first (Jackson; Ribot).

---

## 5. Convergence matrix

**Legend:**
- ● = the discipline gives *causal or quantitative* evidence for that core;
- ○ = conceptual support.

| Discipline | 3.1 gate / hold | 3.2 capacity / compression | 3.3 value selection | 3.4 readout | 3.5 time window | storage ≠ presence |
|---|---|---|---|---|---|---|
| cognitive psychology | ● PBWM, retro-cue | ● Cowan K, chunking | ○ | ● SDT tasks | ○ iconic memory | ● Atkinson–Shiffrin, Baddeley |
| gestalt | ○ multistability | ● Prägnanz = MDL | — | ○ | ○ | — |
| neuropsychology | ● frontal perseveration | ○ | ○ | ○ anosognosia (monitor) | — | ● H.M.-type double dissociations; NB1 |
| developmental | ● A-not-B Δ\* | ○ span growth | ○ DCCS | — | — | ○ |
| psychophysics | — | — | — | ● Weber, d′, DDM, Peirce | ○ scalar timing | — |
| comparative cognition | ● ring attractor (CX) | ○ | ○ | ○ | — | ● MB vs CX across phyla |
| cognitive science | ○ ACT-R buffers | ● VSA capacity law | ○ | — | — | ● declarative vs buffer |
| affective | ● DA gating | — | ● value of holding; Doya map | — | — | ○ |
| psycholinguistics | ○ | ● dependency locality, eye–voice span | ○ | — | ○ | ● in praesentia / in absentia |
| computational psychiatry | ● regime map | — | ● anhedonia, salience | ○ | — | ○ |
| phenomenology | ○ | — | — | — | ● retention / protention | ● retention ≠ reproduction |
| evolutionary | ○ elaboration | ○ modularity with scale | ○ selection early | — | — | ● pallium adds holding |
| embodied | — | — | ● re-sample vs hold | — | ○ action-conditioned prediction | ○ external memory |

**Strongest-supported claims** (● from three or more independent disciplines):
- storage ≠ presence;
- the gate / hold mechanism (§3.1);
- capacity via compression (§3.2).

**Weakest:** the time-window core (§3.5) has mostly conceptual and filtering-theory support, plus postdiction data.

---

## 6. What is new and what is not

**Not new** (prior art the design should cite and not claim):
- gated working memory (O'Reilly & Frank 2006; LSTM, Hochreiter & Schmidhuber 1997);
- attractor holding (Amit; Wang 2001);
- the information bottleneck and predictive information;
- resource-rational analysis (Lieder & Griffiths 2020);
- rate-distortion accounts of WM (Sims 2012);
- VSA;
- Belady caching;
- SDT / DDM.

**What this program adds:**
1. **Storage vs presence as an engineering criterion with a causal test** (§2): the clamped-query dependence test plus the NB1-style lesion pair. Most ML memory work measures recall, which cannot tell the two apart.
2. **The proof that fixed slowness fails and the surprise gate fails** (§3.1 + HP-D P1, P2), tied to a concrete failure in a real system (Nagare RDM-01's distractor-order collapse).
3. **Release as its own optimal operation** (Belady / VoH), with clinical failure modes as its signature.
4. **One parameter table** whose extremes predict the clinical regimes, whose order predicts development and evolution, and whose readout is measured with psychophysics. That makes the whole thing testable as one model rather than 15 analogies.

---

## 7. What would falsify it

1. **A fixed-dynamics system** that solves retro-cue G4 at long D *and* updates within a few steps, with no input-dependent gating anywhere (contradicts §3.1). Watch for hidden gating, such as nonlinear readouts acting as gates (HP-D P1 remark).
2. **Retention without presence:** a system where recall at D ≤ w survives S-lesion *and* z-wipe. That would mean a third carrier we haven't named.
3. **Surprise sufficing:** a surprise-gated system reaching high hold accuracy on predictable cued items (contradicts P2 / §3.3).
4. **No inverted U:** sweeping τ, ΔU or κ in HPM-RS gives monotone curves (contradicts §4).
5. **Capacity not in chunks:** with grouped input, held capacity does not scale with groups (contradicts §3.2 / GB4).
6. **Order violations:** a capacity reliably appears before its predecessor on the elaboration ladder (contradicts the ordering claim).

---

## 8. Open problems

- **Learning the gate.** VoH needs p_use and the time to use, which are predictions about the future. How a system learns them without oracle labels is the main open problem; it is the developmental curriculum's "fade the oracle cue." RL credit assignment over long delays is the hard part.
- **The continuous vs discrete slot question.** Ring attractors (CHS) and discrete latches (HP-D) are both solutions to §3.1. Which a learned system adopts, and when, is unproved [CONJ: discrete for categorical content, continuous for metric content].
- **Integration (U).** §5 shows Gestalt and Bleuler point at a sixth core, *one resultant from many held items*, but it has no formal treatment here beyond "coupling." Candidate formalizations: integrated information-style measures (contested); the global workspace broadcast; binding by synchrony. [OPEN]
- **The monitor.** H5 is an estimate of the agent's own held d′ (§3.4). Whether that suffices for the reflexive claims in the concept doc is a philosophical question as much as a technical one.
- **The bottleneck β.** In biology it is metabolic. In Nagare it is a design choice. Its value sets K, and nothing yet fixes it from first principles.

---

## Sources

- **Per-discipline evidence and anchors:** `<discipline>/maps/primary-sources.md` and `references.md` (each verified against `raw/`).
- **Formal propositions:** `../docs/archive/2026-12-11-pre-core-nagare/Held-Present-Discrete-Design.md`.
- **Specs and smoke tests:** `SPECS.md`.

**Standard results cited here** [K]: Belady 1966; Bialek, Nemenman & Tishby 2001; Chater 1996; Doya 2002; Frady, Kleyko & Sommer 2018; Gibson 1998 (DLT); Grush 2005; Howard 1966; Kramers 1940; Lieder & Griffiths 2020; O'Reilly & Frank 2006; Plate 2003; Shankar & Howard 2012; Sims 2012; Tishby, Pereira & Bialek 1999; Wald 1947; Wang 2001; Wei & Stocker 2015.


---

## Revisions from Nagare Sprint 3 probes (2026-12-10)

- **§3.1 numbers corrected.** The hold condition $\lambda^D \ge 1-\varepsilon$ is far stricter than the simulated criterion (sign held at 0.9 accuracy). The correct condition is signal against stationary noise, $\lambda^D \ge 1.28\sqrt{(1-\lambda)/(1+\lambda)}$. The minimum update time is then 17 / 48 / 147 / 472 steps for D = 16 / 64 / 256 / 1024, not 1,399 at D = 64. The claim is qualitatively unchanged (≈ $D^{0.8}$ growth). "Fixed dynamics" should read *linear* time-invariant: nonlinear and plastic systems gate implicitly.
- **§2 storage vs presence needs a third case.** In RDM-01, A2's post-retrieval writes do not store the value. They sparsely re-strengthen the queried association (a pointer), and the item is re-retrieved without a key at use. This is Cowan-style activated storage: it passes the causal presence test while living in S. Evidence and tables: `docs/archive/2026-12-11-pre-core-nagare/Nagare-RDM-01-Development-Report.md` §9.6; theory §4.3.
