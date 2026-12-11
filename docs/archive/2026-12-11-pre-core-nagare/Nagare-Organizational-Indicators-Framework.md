# Organizational Indicators Framework (OIF)

> A measurement framework for artificial neural systems that asks which consciousness-relevant **organizational properties** a system has, using internal causal tests rather than behaviour alone. Part I is general and fits any recurrent network. Part II instantiates it for Nagare / RDM-01.

Status: **framework v0.1, not a theory of consciousness.** Date: 2026-12-10. Background: `brain/consciousness/` (theories, measures, dynamics, empirical record). Labels follow `Nagare-RDM-Theory.md`: [DERIVED] · [DEV] · [PRED] · [SPEC], plus [BY DESIGN] for a property that is built in rather than shown.

**Non-claims.** No indicator, nor any set of them, shows that a system is conscious. Each indicator measures one property that one or more scientific theories treat as necessary or sufficient. The output is a **profile**, never one score. The question being answered is "what organization did this medium develop, and which theories' properties does it share?" It is not "is it conscious?"

---

# Part I: the general framework

## 1. System model

Every system under test is written as one discrete-time dynamical system with its state split by timescale:

$$X_t = (x^{(1)}_t, x^{(2)}_t, \dots, x^{(k)}_t), \qquad X_{t+1} = \mathcal F_\theta(X_t, u_t), \qquad y_t = D(X_t)$$

- $x^{(1)}$ is the fastest state (activity) and $x^{(k)}$ the slowest one that changes within an episode (fast weights, modulators, memory). Parameters $\theta$ change only between episodes.
- $D$ is a **restricted decoder**: linear, reads one time step, has no recurrence of its own.
- **Units** $V = \{1..N\}$ are the smallest elements of the fast state that the system's own graph connects. Partitions, lesions and perturbations act on units or edges.

**Required access: white-box.** The framework needs the state, the graph and the ability to intervene. A system known only through its I/O cannot be assessed, which is the lesson of the unfolding argument (`brain/consciousness/05-synthesis/02`): any recurrent I/O map has a feedforward equivalent, so behaviour alone cannot separate them.

### 1.1 Intervention set

Every indicator is backed by at least one intervention. Each must be implementable as a flag or hook on the system:

| Code | Intervention | Definition |
|---|---|---|
| `clamp(v, c)` | clamp | hold state component $v$ at value $c$ for a window |
| `perturb(i, δ, t₀)` | perturb | add $\delta e_i$ to the fast state at $t_0$; compare to a paired unperturbed rollout |
| `lesion(E)` | lesion | zero edge set $E$ of the effective connectivity, acutely (at test) or chronically (retrained) |
| `cut(P)` | partition cut | zero every edge crossing partition $P$ |
| `freeze(v)` | freeze | stop the update of a slow component $v$ |
| `linearize` | linearize | replace the activity nonlinearity with the identity |
| `acyclic` | remove loops | keep only the edges of a DAG ordering of units, matched in edge count |
| `inject(r, c)` | local injection | deliver content $c$ only to the units of region $r$ |

### 1.2 Matched controls

- **Matched random intervention:** every targeted lesion, cut or clamp is compared to a random one of equal size and equal total magnitude.
- **Matched baselines:** GRU, gated DeltaNet and a feedforward model of the same parameter count (±15%) and reported state size.
- **Shuffled / surrogate nulls** for every information measure: time shuffles, phase randomization, or label permutation.

## 2. Design principles

1. **Theory → property → measure → intervention → null.** Each indicator names the theory it comes from, gives a computable definition, an intervention that makes it causal, and a null it must beat.
2. **Level vs content.** Some indicators describe the system's *state* (how integrated and differentiated its dynamics are). Others describe *content* (where an item is held, for how long, and who can use it). Both are reported, and kept separate (`brain/consciousness/00-foundations/01` §1).
3. **Representation is not use.** A decodable variable counts only if an intervention on it changes later computation as predicted. Decodability alone is reported as "present, not shown causal."
4. **Calibrate measures before trusting them** (§5). Every state-level measure must first rank known-intact above known-disrupted configurations, the way PCI was benchmarked on wake vs anesthesia before being applied to patients.
5. **Independence.** Passing one indicator is no evidence for another. No aggregate score, no weighting.
6. **Same epistemics as the host program.** Development seeds are never evidence; claims need ≥ 10 preregistered seeds; thresholds are fixed before confirmatory runs.

## 3. Indicator set

Eleven families. IDs are stable; sub-indicators are numbered.

| ID | Property | Source theories | Level / content |
|---|---|---|---|
| **R** | algorithmic recurrence | RPT, IIT, PP | level |
| **P** | prediction, prediction error and precision | PP / active inference | content |
| **L** | open-ended within-episode learning | UAL, plasticity | content |
| **D** | differentiation (state repertoire) | IIT, complexity, dynamic core | level |
| **I** | integration (irreducibility) | IIT, dynamic core | level |
| **K** | dynamical regime (criticality, bistability, metastability) | GNWT ignition, criticality, TTC | level |
| **G** | global availability, ignition and bottleneck | GWT / GNWT | content |
| **E** | endogenous computation (input-free) | RPT, PP, GNWT sustained activity | content |
| **H** | higher-order monitoring | HOT, PRM | content |
| **S** | self-model of own regulation | AST, self-model theory, interoceptive PP | content |
| **O** | autonomous macro-variables (order parameters) | synergetics, causal emergence, IIT exclusion | level |

A twelfth family, **A (agency and embodiment**: AE-1/AE-2 of Butlin et al. 2023), needs a closed sensorimotor loop and is deferred.

### Dependency graph

```
R ──► P ──► L
│     │
├──► D ─┐
├──► I ─┼──► (state profile) ──► K
│       │
└──► G ──► E ──► H ──► S ──► O
```

An arrow means "the measure downstream is uninterpretable unless the upstream one is present", not "implies". For example, a global-availability score in a system with no recurrence is meaningless, and a monitoring readout is only interesting once there is held content to monitor.

---

## 4. Indicator definitions

Notation: $z_t \in \mathbb R^N$ is the fast state; $s$ indexes held-out evaluation episodes; $\mathrm{acc}(\cdot)$ is task accuracy under a stated intervention; $\mathrm{AUROC}$ is the area under the ROC curve.

### R: algorithmic recurrence

*Source:* RPT (stage 3 local recurrence), IIT (feedforward ⇒ Φ = 0), PP (iterative inference).

- **R1 iteration dependence.** Accuracy as a function of the number $T$ of internal steps at the query, $T \in \{0, 1, 2, 4, 16\}$. Present if $\mathrm{acc}(T)$ increases for some $T > 1$.
- **R2 acyclic control.** $\Delta_R = \mathrm{acc}(\text{intact}) - \mathrm{acc}(\texttt{acyclic})$, retrained, at matched edge count. Present if $\Delta_R > 0$ with CI above 0.
- **R3 settling.** Fraction of episodes whose state converges ($\lVert z_{t+1} - z_t\rVert < \epsilon$) or enters a recurrent orbit during input-free steps; the late state differs from the first-step state ($\lVert z_T - z_1 \rVert$ above noise).

*Null:* matched feedforward network. *Failure mode:* recurrence that only adds depth (R2 retrained gap → 0).

### P: prediction, prediction error, precision

*Source:* predictive coding; precision weighting (`brain/consciousness/01-theories/03`).

- **P1 expectation suppression.** For a token repeated $r$ times, the error energy $\lVert\varepsilon\rVert^2$ falls with $r$. Report the slope of $\log\lVert\varepsilon_r\rVert^2$ against $r$.
- **P2 mismatch response (MMN analogue).** Oddball sequences $A^n B$: $\mathrm{MMN} = \lVert\varepsilon_B\rVert^2 / \lVert\varepsilon_{A_n}\rVert^2$, compared to the same $B$ after a random context. Present if MMN > 1 and grows with $n$.
- **P3 precision weighting.** Corrupt a subset of input channels with noise of variance $\sigma^2$. Present if the update gain on those channels (write gate, or effective $\partial z/\partial u$) falls monotonically with $\sigma^2$ while task accuracy is preserved above an unweighted control.
- **P4 relevance vs surprise.** On sequences where a surprising token is irrelevant and a predictable one is needed, compare gate opening. Distinguishes a surprise gate from a utility gate.

*Intervention:* `clamp` the error signal to zero → writes and updates should stop (for systems where they depend on it).

### L: open-ended within-episode learning

*Source:* Unlimited Associative Learning as a transition marker (Ginsburg & Jablonka 2019); trace conditioning needs awareness in humans (Clark & Squire 1998). Here these are behavioural markers of fast plasticity, not of experience.

- **L1 trace association.** A pairing presented, then a gap of $D$ items (blanks, then distractors), then a probe. Accuracy vs $D$.
- **L2 second-order association.** $A{\to}B$ and later $B{\to}C$ in one episode; probe $A$, expecting $C$, without $A{\to}C$ ever shown (two-hop).
- **L3 compound / configural.** The target depends on a conjunction ($A{\wedge}B \to v$, $A{\wedge}C \to w$) and neither element alone predicts it.
- **L4 non-interference.** Accuracy on old pairs after $P$ new ones (capacity curve), beyond the trained $P$.

*Intervention:* `freeze` the fast-weight state → L1–L4 should fall to the floor.

### D: differentiation

*Source:* IIT information axiom, neural complexity, signal diversity (`brain/consciousness/02-measures/02`).

- **D1 participation ratio** of the fast-state covariance across episodes and steps: $\mathrm{PR} = (\sum\lambda_i)^2 / \sum\lambda_i^2$; report $\mathrm{PR}/N$.
- **D2 Lempel–Ziv complexity** of the binarized (median-split per unit) unit × time matrix, normalized by a shuffled surrogate.
- **D3 state entropy** of binarized patterns on held-out episodes (plug-in with Miller–Madow correction, or an NSB estimate).

### I: integration

*Source:* IIT, dynamic core. All are proxies. None is IIT's Φ.

- **I1 causal cut test.** For partitions $P$, compute $\Delta_P = \mathrm{acc}(\text{intact}) - \mathrm{acc}(\texttt{cut}(P))$ against a matched random edge removal of the same count that does not cross $P$. The **integration margin** is $\min_P(\Delta_P - \Delta_{\text{rand}})$ over a search of bipartitions (contiguous arcs, spectral bisection of the graph, random), with the minimizing partition reported as the empirical MIB.
- **I2 Gaussian integrated information.** Fit a VAR(1) to fast-state trajectories on held-out episodes: $z_{t+1} = A z_t + \xi$, $\xi \sim \mathcal N(0, \Sigma_\xi)$. With stationary covariance $\Sigma$:
  $$I(z_t; z_{t+1}) = \tfrac12 \ln\frac{\det\Sigma}{\det\Sigma_\xi}$$
  Report $\Phi_{\text{WMS}} = I(z_t;z_{t+1}) - \sum_k I(M^k_t; M^k_{t+1})$ at the MIB (normalized as in Barrett & Seth 2011), and $\Phi_G$ by m-projection onto the cut model (Oizumi, Tsuchiya & Amari 2016) when its iterative solver is affordable.
- **I3 perturbational complexity (PCI analogue: "zap and zip").** At a held state ($t_0$ in a delay), apply `perturb(i, δ, t₀)` and compute the paired response $R_{jt} = z'_{j,t} - z_{j,t}$ for $t \in [t_0, t_0 + T]$. Binarize with $SS_{jt} = \mathbb 1[\lvert R_{jt}\rvert > \tau]$, where $\tau$ is the 99th percentile of $\lvert R\rvert$ under sham perturbations ($\delta$ at noise level). Then
  $$\mathrm{PCI}_{\text{sim}} = \frac{c_L(SS)\,\log_2 L}{L\, H(p)}, \qquad L = N \cdot T,\ \ p = \text{fraction of ones},\ \ H(p) = -p\log_2 p - (1-p)\log_2(1-p)$$
  averaged over perturbed units $i$ and over $t_0$. High only when a perturbation spreads widely (integration) **and** the spread is not stereotyped (differentiation).
- **I4 tiny exact Φ** (sanity only). On a $\le 10$-unit binarized version of the medium, compute IIT 3.0/4.0 Φ with PyPhi and check that I1–I3 rank the same configurations in the same order.

*Caveat:* IIT locates Φ in physical causal structure. A simulation on conventional hardware has near-zero physical Φ whatever it simulates. These indicators measure the **model-level** causal structure, the TPM of the simulated system under intervention, and say nothing beyond that.

### K: dynamical regime

*Source:* criticality, GNWT ignition as a saddle-node, metastability (`brain/consciousness/03-dynamics/01`).

- **K1 local stability.** The spectral radius $\rho(J_t)$ of the one-step Jacobian $J_t = \partial z_{t+1}/\partial z_t$ along held-out trajectories, and the largest Lyapunov exponent $\lambda_1$ by QR iteration. Regimes: $\lambda_1 < 0$ contracting, $\approx 0$ marginal, $> 0$ chaotic.
- **K2 perturbation branching ratio.** From I3's response, $\sigma = \langle n_{t+1} / n_t \rangle$ where $n_t = \sum_j SS_{jt}$. $\sigma < 1$ subcritical, $\approx 1$ critical, $> 1$ supercritical.
- **K3 ignition.** Sweep the input strength $\alpha$ of a probe item. Present if the distribution of the held response is **bimodal** at intermediate $\alpha$ (bimodality coefficient $\mathrm{BC} = (\gamma^2 + 1)/(\kappa + 3(n-1)^2/((n-2)(n-3))) > 0.555$, where $\gamma$ is skewness and $\kappa$ excess kurtosis) **and** shows **hysteresis** (up-sweep and down-sweep thresholds differ).
- **K4 metastability.** The temporal variance of a global coherence measure (for scalar units: the leading principal component's variance fraction over sliding windows; for oscillatory units: the Kuramoto $r(t)$).

### G: global availability, ignition, bottleneck

*Source:* GWT/GNWT. The test asks whether something functionally equivalent to a workspace develops **without one being built**. Widespread activity is not enough (`brain/consciousness/01-theories/01`).

- **G1 broadcast map.** `inject(r, c)` content into region $r$. For every other region $r'$ and lag $\ell$, train a held-out linear probe for $c$ from $z_{r'}$. Availability is $\mathcal A(\ell) = $ the fraction of regions with decodable $c$. Causal check: lesion $r$ after $\ell$ steps; if $c$ remains usable downstream, it has been copied rather than merely transmitted.
- **G2 multiple consumers.** One held content serves at least two different downstream functions (e.g., $v + o$ and "is $v$ equal to $w$?") from the same state with no re-presentation. Present if both succeed above threshold and a lesion of the shared representation abolishes both.
- **G3 bottleneck.** Two contents injected with lag $\ell$. A workspace predicts competition: the availability of the second is impaired at short lags (an attentional-blink curve) and is all-or-none per trial (bimodal, cf. K3). No bottleneck means parallel availability, which is a negative result for G3, not a failure of the system.
- **G4 active maintenance under distraction.** Content retrieved into fast activity is kept usable through $D$ distractors that arrive **after** retrieval. Report the before/after-retrieval pair (distractors before the probe vs after it). Maintenance in slow state (activity-silent) and maintenance in activity are reported separately.
- **G5 offset response** (COGITATE-style). When an item is removed or replaced, is there a second state transition ("workspace update"), or is the held state left to decay? Measured as the change in $\lVert z\rVert$ and in decoded content at offset vs a matched sham.

### E: endogenous computation

*Source:* sustained recurrent activity; the "internal thought" row of Nagare's theory §5.

- **E1 input-free gain.** Accuracy on a task that needs an inference step (L2 two-hop) as a function of input-free steps $T \in \{0, 4, 16\}$, against baselines given the same steps.
- **E2 replay decodability.** During input-free steps, decode which stored items are reactivated, and in which order.
- **E3 causal replay.** `clamp` or lesion the reactivated content mid-rollout; the answer must degrade relative to a matched random clamp.

### H: higher-order monitoring

*Source:* HOT, Perceptual Reality Monitoring; signal detection math (`brain/consciousness/01-theories/04`).

- **H1 type-2 sensitivity.** Train a linear confidence probe $c = \sigma(w^\top z_{\text{query}})$ to predict whether the system's own answer is correct, on held-out episodes. Report the type-2 AUROC, and **meta-d′ / d′ (M-ratio)** on a binary version of the task. *Null:* the same probe from stimulus-only features (sequence length, $P$, $D$, distractor count). Present only if the internal probe beats the stimulus-only probe, i.e., the state carries information about its own processing beyond task difficulty.
- **H2 reality monitoring.** Discriminate input-driven steps from input-free (generated) steps using $z$ alone, matched for activity norm. Present if AUROC > 0.5 with CI above 0.5 after norm matching.
- **H3 causal use (HOT-3).** The monitoring variable regulates the system: clamping the confidence direction $w$ in $z$ changes write gating, think duration or answer commitment, as predicted by its sign. Without H3, H1 is a readout of the experimenter's, not of the system's.

### S: self-model of own regulation

*Source:* Attention Schema Theory (a controller contains a model of what it controls; good regulator theorem), self-model theory, interoceptive inference.

- **S1 regulation decodability.** A low-dimensional summary of the system's own regulatory state (gates, gains, write rates, fast-weight norm) is linearly decodable from the fast state **ahead** of its change (prediction, not echo): predict $m_{t+k}$ from $z_t$ beyond what $m_t$ alone predicts.
- **S2 control dependence.** Lesion the S1 representation in $z$: control of regulation degrades (gates open on the wrong items, holding fails) more than after a matched random lesion, while first-order processing on clean sequences is spared. This is AST's prediction that attention control, not attention itself, depends on the schema.

### O: autonomous macro-variables

*Source:* synergetics (order parameters, slaving, circular causality), causal emergence, Nagare theory §10.

- **O1 closure.** Fit a low-dimensional readout $q_t = \Psi(X_t)$ (PCA of the full state, linear first) and a map $q_{t+1} \approx G(q_t, u_t)$ on held-out episodes. Closure error $e_O = \mathbb E\lVert q_{t+1} - G(q_t,u_t)\rVert^2 / \operatorname{Var}(q)$, against the same fit on time-shuffled data.
- **O2 downward causation test.** `clamp` or shift $q$ (by editing the state components that define it): later micro activity and behaviour follow $G$'s prediction, beyond a matched random shift.
- **O3 emergence criterion** (Rosas et al. 2020). For a macro feature $V_t$, $\Psi(V) = I(V_t; V_{t+1}) - \sum_j I(z_{j,t}; V_{t+1}) > 0$ is sufficient for causal emergence. Estimate with a Gaussian or KSG estimator and a surrogate null.

## 5. Calibration protocol (disrupted states)

State-level measures (D, I, K, O3) are calibrated before use, mirroring how PCI was validated on wake vs sleep and anesthesia before being applied to unresponsive patients (`brain/consciousness/04-empirical/03`).

**Benchmark set.** One trained system, evaluated in configurations whose functional competence is known from behaviour:

| Code | Disruption | Brain analogue | Expected behaviour |
|---|---|---|---|
| C0 | intact | wake | task-competent |
| C1 | no slow-state writing | amnesia | loses memory, keeps single-step mapping |
| C2 | constant modulators | loss of neuromodulatory tone | loses holding |
| C3 | `acyclic` | feedforward sweep only | loses recurrence-dependent tasks |
| C4 | gain × 0.3 (subcritical) | anesthesia / NREM | activity dies out |
| C5 | gain × 3 (saturation) | generalized seizure | hypersynchronized, stereotyped |
| C6 | `linearize` | — | loses basins, if any |
| C7 | random rewiring (degree kept) | diffuse injury | graded loss |

**Pass rule for a measure.** Across C0–C7 and seeds, the measure must separate task-competent from task-incompetent configurations with AUROC ≥ 0.9, and it must be **non-monotonic in gain**: lower in both C4 and C5 than in C0. A measure that rises with saturation measures activity, not organization. The threshold that best separates them, at a fixed sensitivity, is the system's analogue of PCI\* and is frozen before confirmatory use.

Measures that fail calibration are reported and dropped. They are not reinterpreted.

## 6. Content protocol (COGITATE-style)

For each held item, answer four questions with pre-registered predictions:

| Question | Measurement |
|---|---|
| **Where** is the content? | decode from each state component separately (fast activity, fast weights, modulators) and from each region |
| **How long**? | does decoded content track the item's duration and delay, or decay or switch at fixed times? |
| **Offset**? | is there a state transition when the item ends (G5)? |
| **Task relevance**? | same item, relevant vs irrelevant to the eventual query; compare decodability and protection |

**Report confound analogue.** The trained decoder reads the query step, so query-step decodability is partly "report". Probes trained at non-query times on episodes that never query that item are the no-report condition. Claims about held content rest on the no-report probes.

## 7. Reporting

Each assessed system yields one profile table:

| ID | Sub-indicator | Value (mean, seed range or CI) | Null | Causal test passed? | Calibrated? | Label |
|---|---|---|---|---|---|---|

with labels `absent` · `present, not causal` · `present and causal` · `by design` · `untested`. Baselines get the same table. Comparisons are per row only.

---

# Part II: Nagare instantiation (RDM-01)

## 8. State mapping

| Framework | RDM-01 (`nagare/rdm/medium.py`) |
|---|---|
| fast state $x^{(1)}$ | activity $z$ (N = 64 scalar units, tanh) |
| slow state $x^{(2)}$ | fast synapses $S$ on a ring graph of degree 8 (512 live entries) |
| slow state $x^{(3)}$ | modulators $m$ and activity average $\bar a$ |
| parameters $\theta$ | $W$, $E$, $a$, $b$, $\lambda$, $\eta$, $\mu$ weights, decoder |
| prediction error | $\varepsilon_t = d_t - ((W+S_t)\circ A)\,z_t$ |
| restricted decoder | `self.out`, linear on $z$ at the final step |
| regions | contiguous arcs of the ring (8 arcs of 8 units), plus random partitions |

Every intervention in §1.1 maps onto an existing flag or a small hook:

| Intervention | RDM-01 |
|---|---|
| `freeze(S)` | `freeze_S=True` |
| constant modulators | `const_m=True` |
| `linearize` | `linear=True` |
| dense control | `dense=True` |
| input-free steps | `think=T` |
| `perturb`, `clamp`, `lesion`, `cut`, `acyclic`, `inject` | **new**: a mask on $A$ (lesion, cut, acyclic), a pre-step hook on $z$ (perturb, clamp), a restricted embedding (inject) |

## 9. Current profile [DEV]

From `Nagare-RDM-01-Development-Report.md` (seeds 100–102; probes seed 100). Development only, never evidence.

| ID | Status | Basis |
|---|---|---|
| R | **by design**; R1–R3 untested | ring recurrence; retrieval runs through $W+S$; `think=1` only |
| P1 | **by design**, partly measured | delta write stops once the input is predicted [DERIVED]; $\varepsilon^2$ lower on distractors (0.064) than on pairs (0.147) and query (0.658) [DEV] |
| P2, P3 | untested | |
| P4 | **open, central** | the gate selects by surprise; holding retrieved content needs a relevance signal (theory open question 2) |
| L1 | **present** [DEV] | binding(8) pair-correct 1.000; recall at 120 → 240 is 1.000; distractors *before* the query 0.991 (A3s) |
| L2–L4 | untested | P = 6/8 beyond training not yet run |
| D, I, K | untested | no state-level measure computed yet |
| G1–G3, G5 | untested | |
| **G4** | **absent** [DEV] | distractors *after* the query: 0.50 (A3s), 0.60 (A2). Three remedies failed (slow units, latch, longer training) |
| E | untested | |
| H, S, O | untested | Stage 07 |

**The profile has a shape: storage without active maintenance.** The medium holds what it writes into $S$ (L1, activity-silent, as in Mongillo et al. 2008) and loses what it retrieves into $z$ (G4). In framework terms, Stage 02's failure is a missing **workspace-like** property: retrieved content kept active, protected from new input, and available to later operations. That is what GNWT's sustained ignited state supplies, and what RPT and IIT would place in sustained recurrent activity in posterior cortex.

## 10. Reading the Stage 02 remedies through the theories

Each candidate remedy in theory §12 corresponds to a known mechanism, and each predicts a different indicator signature, so the framework can tell them apart before accuracy does.

| Remedy | Theoretical counterpart | Distinguishing prediction [PRED] |
|---|---|---|
| (a) retrieval as a write | activity-silent working memory refreshed by re-entry; "conscious access enables encoding" (GNWT) | a write burst at retrieval while $\varepsilon \approx 0$ (needs $\eta_0 > 0$ or a non-surprise write signal); retrieved content becomes decodable from $S$ after retrieval; G4 survives a `clamp` of $z$ to noise after retrieval |
| (b) attractor holding | ignition (GNWT saddle-node), Hopfield basins | **K3 bimodal and hysteretic** retrieved state; perturbations of small norm at retrieval decay back (contracting $\rho(J) < 1$ locally); fails under `linearize` |
| (c) relevance modulation | precision weighting (PP), attention control (AST) | **P4 passes**: the gate tracks query relevance, not surprise; the gate opens on the predictable but relevant retrieved value; G4 fails under `const_m` |

The before/after-retrieval pair stays the accuracy test. These signatures say *which* mechanism produced a pass, which matters for the reduction claim (H2 in theory §8.5): if (b) works only with a separate autoassociative term, clean-up is a second mechanism.

## 11. Mapping to the roadmap

| Stage (theory §9) | Indicators gating or informed by it |
|---|---|
| 01 associative | L1, L4; baseline D, I3, K1–K2; calibration set C0–C7 built here |
| 02 contextual | **G4**, P3, P4, G5; content protocol (§6) |
| 03 compositional | G2 (multiple consumers), R1; induced-operation test (theory §4.1) |
| 04 decisional | K3 ignition / bistability; G3 bottleneck |
| 05 developmental | I1 under lesion and recovery; C7 recovery |
| 06 endogenous | E1–E3; H2 reality monitoring |
| 07 reflexive | H1, H3, S1–S2, O1–O3 (theory §10 = O1 + O2) |

These sit beside the theory's own gate tests; they do not replace them.

## 12. Framework-motivated experiments

Proposals the framework adds to the Nagare program. None changes the theory.

1. **Calibration set on RDM-01 now** (cheap). Run C0–C7 on the existing A3s checkpoint and compute D1, D2, I3, K1 and K2. This tells us which state measures work on this medium before any claim needs them.
2. **Graph topology vs integration.** A ring of degree 8 (N = 64) is split into two arcs by cutting only 20 of its 256 undirected edges, so integration is limited by geometry. A small-world graph (Watts–Strogatz rewiring at matched degree) keeps every unit's neighbourhood sparse, which is what surprise locality needs (theory §4.3), and lowers path length. Prediction [PRED]: higher I1 margin and I3, with no change to L1. If G4 also improves, holding depends on integration.
3. **No-report content probes** (§6) on the distractor-after-query task: is the retrieved value present in $z$ and lost, or never stably present? This separates a maintenance failure from a retrieval-format failure.
4. **Type-2 probe as an early H1 check.** It costs one linear probe on existing runs and gives a baseline for Stage 07.

## 13. Implementation plan

New module `nagare/rdm/indicators.py`, tested in `nagare/tests/test_indicators.py`. Cheap first.

| Function | Indicator | Cost |
|---|---|---|
| `hooks(model)`: edge mask, z pre-step hook, region inject | interventions §1.1 | small edit to `Medium.step` |
| `participation_ratio(Z)` · `lz_complexity(B)` | D1, D2 | trivial |
| `jacobian_spectrum(model, traj)` · `lyapunov(model, traj)` | K1 | autograd, one rollout |
| `pci_sim(model, x, t0, units, delta)` | I3, K2 | 2 rollouts per unit |
| `cut_test(model, task, partitions)` | I1 | one eval per partition |
| `phi_gaussian(Z, partition)` · `mib_search(Z)` | I2 | covariance algebra |
| `ignition_sweep(model, alphas)` · `bimodality(x)` | K3 | one eval per α |
| `broadcast_map(model, region, lags)` | G1 | probes per region |
| `type2(probe_scores, correct)` · `meta_d(...)` | H1 | trivial |
| `closure(model, k)` · `emergence_psi(Z, V)` | O1, O3 | PCA + regression; KSG |

**Tests to write first:** PCI$_\text{sim}$ is near 0 for a decoupled medium and for a fully saturated one, and higher in between; $\Phi_{\text{WMS}} = 0$ for independent units; the cut test is 0 when the partition cuts no edges; the bimodality coefficient is > 0.555 on a known mixture; the Jacobian spectrum of a linear medium equals the eigenvalues of its matrix.

## 14. Limits

- **Proxies validated on brains are not validated here.** §5 replaces that validation with an internal one, which is weaker: it shows that a measure tracks *function* in this system, not consciousness.
- **Functionalism is assumed** for every indicator except the IIT caveat in §4 (I). On IIT's own terms, Nagare on a GPU has negligible physical Φ, and only neuromorphic hardware realizing the medium's causal graph could change that.
- **Indicator ≠ theory test.** Showing GNWT-like ignition in a medium does not confirm GNWT for brains. It shows the property is reachable by this kind of adaptive organization, which is the question Nagare can actually answer.
- **Small systems.** With N = 64, information estimates are well-conditioned, but region-level results (G1, I1) rest on 8 arcs of 8 units; scale before generalizing.
- Thresholds in this document are templates. Numeric thresholds are fixed at preregistration, per stage.
