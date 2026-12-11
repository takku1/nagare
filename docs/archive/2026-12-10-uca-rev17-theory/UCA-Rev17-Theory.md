# UCA rev17: the self-writing medium

> **Activity computes; slower state remembers what activity did and decides what it does next; surprise decides when to write.**

Status: **core theory, not a specification.** Date: 2026-12-10. Self-contained: everything this note relies on, including earlier results and task definitions, is stated in it.

**All mathematics here is provisional.** Each equation is one candidate form of a principle. The principles are the theory; the equations can be replaced.

**Labels.** [BIO] established biological observation · [MODEL] supported computational model · [UCA+] earlier UCA success (development seeds, optimistic) · [UCA−] earlier UCA failure (development seeds) · [PRED] untested prediction · [SPEC] speculation.

**Reader map.** Neuroscientist: §1, §2, §5, §9. ML researcher: §1, §3, §4, §7, §8, §9. Deciding whether to pursue it: §1, §3, §8, §9.

---

## 1. The core concept

An intelligent medium writes its own activity into slower state, gated by its own surprise, and reads that state back as the conditions of its next activity.

```
          writes (gated by surprise)
 fast activity  ───────────────►  slower state
      ▲                                │
      └──────── shapes dynamics ───────┘
          (reads back as parameters)
```

The same slow state is **memory** seen from the write side (it records what activity did) and **context** seen from the read side (it sets how activity unfolds). The theory has two ingredients: **this loop**, and **a nonlinear medium** for it to run in. The claim is a **reduction**: memory, context, holding, composition, clean-up and decision are this one loop in this one medium, not several mechanisms sharing a vocabulary. §8.3 states the test that would show the reduction false.

## 2. Where this comes from in the brain

The brain repeats one pattern at every timescale: a fast process leaves a trace in a slower one, which then changes the fast process. Nothing in this list is a module.

| Fast process | Slower trace | Read back as | Status |
|---|---|---|---|
| spiking | short-term facilitation and depression (100 ms – s) | which inputs a neuron responds to next; items held through silent delays | [BIO] facilitation; [MODEL] activity-silent working memory |
| co-activity | fast Hebbian change in hippocampal synapses (s) | pattern completion from a partial cue | [BIO] |
| co-activity + a modulatory third factor | long-term potentiation (min – days) | persistent connectivity | [BIO] third-factor gating, typically tied to novelty, surprise or reward |
| novelty, uncertainty, reward | neuromodulator tone (s – min) | learning rate, gain, encoding vs retrieval mode | [BIO] effects; [MODEL] encoding/retrieval switch |
| activity level | homeostatic scaling, intrinsic excitability (h) | gain and threshold | [BIO] |
| waking experience | replay into cortex (sleep) | slow structured knowledge | [BIO] replay; [MODEL] complementary learning systems |

Slowness is spread through the medium, not housed in a memory unit: cortical areas form a hierarchy of intrinsic timescales from sensory (fast) to prefrontal (slow) [BIO].

## 3. Why the earlier revisions point the same way

Revisions 12–16 built a recurrent fabric of complex oscillators with dense learned coupling, a context register, a gated query register, explicit bind/unbind and learned rotations of the held query. Models had ≈ 7,300 parameters; tasks use 8 value tokens, 8 key tokens, a blank, a query token and 4 operators.

**Successes [UCA+]:**
- Explicit, invertible bind/unbind gave binding: pair-correct 0.997 against ≈ 0.41 for nine models without it (fresh seeds). Real-valued, dynamics-free and coupling-free versions matched it.
- Gates that see the current state solved same-token-different-role: 0.997 against 0.64–0.77 for token-only gates.
- Rotating the held query with each operator solved chains of four: 0.994–0.999, mostly because of rotation; real pair rotation reached 0.83–0.97.
- Dense coupling and oscillation could be removed without loss on every successful task, yet cost 85–95% of the compute.

**Failures [UCA−]:**
- Distractors overwrote the held query: 16 distractors 0.50–0.57, 64 distractors 0.12–0.50; query drift 0.57–0.83.
- Long chains: chain8 0.13–0.52, chain16 ≈ 0.10.
- Unseen operator combinations: 0.23–0.35 against 1.000 in distribution. **Giving operators a non-commuting group (SO(4)) did not help** (0.29–0.35 against 0.28–0.34 for commuting rotations): the right algebra is necessary, not sufficient.
- Twice the trained delay: 0.00–0.76.

**Reading through the core concept.** Every success was something written into a slow variable and read back: the bind wrote into state, the gated register held, and the rotation updated a held state. Every failure was content stored in fast activity, where new input overwrites it. The slow coupling, the one component on the wrong timescale (learned over training, never written within a sequence), did nothing. The fabric had the loop of §1 only where it was hand-built, and lacked it everywhere else.

The SO(4) result adds a second lesson: having operators of the right *form* is not the same as having learned *operations*. Each operator was trained only in the pairs it appeared in, and the readout could absorb pair-specific effects. An operation must be a stable, reusable function, and §4.1 makes that a definition with a test.

## 4. The model

Three kinds of state, one medium. Nothing is assigned a cognitive role.

| State | What it is | Timescale |
|---|---|---|
| $z$ | activity of $N$ small units | fast |
| $S$ | fast synaptic state, **sparse and local**: $S_{ij}$ exists only on edges of a local graph | slow within an episode |
| $m$ | local modulatory signals, one per unit | in between |

Persistent weights $W$ (same sparsity) and structure are the same loop one level slower, added later.

### 4.1 Activity reads slow state as its conditions

$$z_{t+1}=\Phi\big(z_t,\;u_t;\;W+S_t,\;m_t\big)\qquad\text{[provisional]}$$

The effective connectivity is $W+S_t$: what was written this episode changes how activity flows. $\Phi$ is nonlinear (for example, saturating), which is the second ingredient. Modulators set gain and excitability.

**$\Phi$ is local by construction.** It acts unit by unit:

$$z_{i,t+1}=\phi\Big(z_{i,t},\;\textstyle\sum_{j\in\mathcal N(i)}(W+S_t)_{ij}\,z_{j,t},\;u_{i,t},\;m_{i,t-1}\Big),$$

with one shared nonlinearity $\phi$ and no global operation (no layer normalization, softmax or global gain) anywhere inside $\Phi$. Unit $i$'s next state, and therefore its prediction and error (§4.2), depend only on its neighborhood. A global operation inside $\Phi$ would leak non-local information into surprise even with sparse $W$ and $S$, and is excluded.

**Multi-step notation.** $\Phi^T(z_0,u_{1:T};\,W+S,\,m)$ means $T$ applications of $\Phi$ with a **fixed** number of steps $T$ (not run to convergence), fed the input sequence $u_{1:T}$; $u_t=0$ means an input-free step. Unless stated otherwise, $S$ and $m$ evolve during the $T$ steps under §4.2–§4.3. Where a test needs them held fixed, that is stated.

**Definition: induced operation.** Slow state $(S,m)$ *induces* an operation $f$ when, with a fixed restricted decoder $D$ (linear, shared across contexts),

$$\Pr_{u\sim\mathcal U}\Big[\,D\big(\Phi^T(z_0,u;W+S,m)\big)=f(u)\Big]\ge1-\varepsilon$$

for a **family** of inputs $\mathcal U$ that includes inputs never seen with that $(S,m)$ in training. Different slow states must induce different functions, and the map from slow state to function must be learnable. A trajectory difference that does not meet this standard is not an operation.

**Composition** is then testable: if $(S_a,m_a)$ induces $f_a$ and $(S_b,m_b)$ induces $f_b$, running them in sequence induces $f_b\circ f_a$ on held-out pairs $(a,b)$.

**State carry-over in composition.** The two windows run back to back as one continuous rollout: $z$, $S$ and $m$ evolve under §4.2–§4.3 throughout, so the second window starts from whatever the first window left, $(S_a',m_a')$, not from the raw $(S_a,m_a)$. That is the operational definition of $\mathcal O_b\circ\mathcal O_a$. A diagnostic variant holds $S$ and $m$ fixed within each window, and separates failures of composition from drift in slow state during the first window.

### 4.2 Slow state is written by surprise

$$\hat z_{t+1}=\Phi\big(z_t,\,0;\,W+S_t,\,m_{t-1}\big),\qquad \varepsilon_{t+1}=z_{t+1}-\hat z_{t+1},\qquad S_{t+1}=\lambda S_t+\eta(m_t)\,\varepsilon_{t+1}\,z_t^{\top}\big|_{\text{local edges}}\qquad\text{[provisional]}$$

**What the prediction is.** $\hat z$ is what the medium's own recurrence would do with **no input**, through the same nonlinear $\Phi$. So $\varepsilon$ is the part of the next activity that the internal dynamics did not anticipate: input the medium could not predict. Using the full $\Phi$ (not a linear map) keeps the medium's nonlinearity out of the surprise signal; excluding $u_t$ is deliberate, because the input's unpredicted effect is exactly what should be written. Once a sequence is learned, the recurrence anticipates it and the error, and the write, shrink. A purely linear predictor $(W+S_t)z_t$ is a declared variant only; its error mixes true novelty, input and nonlinear curvature. The write uses the outer product of the error with presynaptic activity, so it is an approximate (not exact gradient) delta rule when $\Phi$ is nonlinear.

**Execution order within one step** (no off-by-one):
1. $z_{t+1}=\Phi(z_t,u_t;W+S_t,m_{t-1})$ (fast step, using the previous modulators);
2. $\hat z_{t+1}$ and $\varepsilon_{t+1}$ (prediction from $S_t$, before any write);
3. $\bar a_t$ updated from $z_{t+1}$ (§4.3), then $m_t=\mu(\text{local }\varepsilon_{t+1}^2,\ \bar a_t-a^\star)$ (modulators from this step's surprise and activity);
4. $S_{t+1}$ written with gate $\eta(m_t)$.

**This is a gated delta rule on a fast-weight matrix, a known mechanism** (fast-weight programmers, DeltaNet). The theory does not claim the rule is new. It claims the rule, running in a nonlinear medium, is **the whole loop**: memory, context, holding, composition, clean-up and decision are this write seen at different moments. Whether that reduction holds is the empirical question (§8.3).

The order is causal and free of circularity: the error uses the *old* $S_t$; the write produces $S_{t+1}$.

**How local is it.** The update of $S_{ij}$ needs the postsynaptic unit's error $\varepsilon_i$, the presynaptic activity $z_j$ and the postsynaptic modulator $m_i$. That is a **three-factor rule with the error as one factor**: local to the synapse given that unit $i$ makes its own error available to its incoming synapses, as in predictive-coding and dendritic error models [MODEL]. It is not single-synapse local, and the theory does not claim it is.

- **It binds.** The outer product associates two patterns; reading through the same synapses retrieves one from the other.
- **It limits self-interference.** Familiar patterns produce little error and little change; repeated writes overwrite rather than pile up.
- **It predicts.** $\hat z_{t+1}$ is a prediction of the medium's next activity. Whether that prediction can be *used* as a self-model, causally controlling computation, is [SPEC] and is not a consequence of the write rule.

### 4.3 Modulators gate writing and set the regime

$$m_{i,t}=\mu\Big(\textstyle\sum_{j\in\mathcal N(i)}\varepsilon_{j,t+1}^2,\;\bar a_{i,t}-a^\star\Big)\qquad\text{[provisional]}$$

Unit $i$'s modulator reads two signals from its own neighborhood $\mathcal N(i)$: local surprise, and how far its recent activity $\bar a_i$ sits from a homeostatic set point. High surprise opens writing; low surprise closes it, so familiar or irrelevant input cannot overwrite what is held. Deviation from the set point adjusts gain.

**Activity average.** $\bar a_{i,t}=(1-\kappa)\,\bar a_{i,t-1}+\kappa\,\lvert z_{i,t+1}\rvert^2$, an exponential moving average of the unit's own activity, updated in step 3 of the execution order from the new state $z_{t+1}$; $\kappa$ is a learned rate in $(0,1)$ and $\bar a_{i,0}=a^\star$.

**Locality is a requirement, not a hope.** With the unit-wise $\Phi$ of §4.1, unit $i$'s prediction uses only its incoming edges, so surprise is local **only if $W$ and $S$ are sparse and local**. A dense $W$, as in the earlier fabric, makes surprise global and reduces the theory to "a delta rule with a learned global gate". The model therefore fixes $W$ and $S$ to a sparse local graph; the cost of that restriction is measured (§8).

**Gate shape is an experimental arm.** $\eta(m)=\eta_0+\eta_1\,g(m)$ with $g$ either a step ("write when surprised") or smooth ("write in proportion to surprise"). These are different theories and predict different behavior under graded surprise; both are run.

**Predictable but needed.** Pure surprise gating starves writes for content that is predictable yet must still be recorded or accumulated, and fails whenever the recurrence predicts badly. Two safeguards are declared, each with an ablation: a learned baseline write rate $\eta_0\ge0$, so writing never fully stops; and a test set in which predictable items must be stored. These tasks decide open question 2 in §9:

| Task | Definition | Floor | Threshold [PRED] |
|---|---|---|---|
| **familiar re-binding** | binding(4) in which two of the four pairs were also shown in each of the previous 3 episodes (same key, same value), queried on a familiar key after 16 distractors | 1/8 | ≥ 0.90, and no worse than on novel keys by more than 0.05 |
| **count** | a target token, then 20 tokens in which the target recurs 1–7 times at random positions, QUERY; answer the count | 1/7 | ≥ 0.90 |

Both are run with $\eta_0$ learned and with $\eta_0$ forced to 0. If the tasks pass only with $\eta_0>0$ and $\eta_0$ is large on ordinary tasks too, the gate is regulation, not selection.

### 4.4 Clean-up and decisions need the nonlinearity

A delta rule alone converges to a least-squares map, which has no discrete attractors. Basins come from the nonlinear $\Phi$ acting on $W+S$: a saturating medium with Hebbian-like structure in its connectivity can be multi-stable [MODEL: Hopfield-type networks]. Whether delta-written $S$ in a saturating $\Phi$ yields usable basins is **open**. If clean-up and decisions require a separate mechanism (a dedicated Hebbian term, an energy function), the reduction is partly false, and §8.3 detects that.

### 4.5 Learning in two loops

- **Inside an episode:** only the local laws above run. No gradient touches $S$ or $m$.
- **Across episodes:** gradients train the law's parameters ($\Phi$'s parameters, $W$, $\mu$, $\lambda$, $\eta$, decoder). The medium learns *how to write itself*, not what to store.

## 5. How the capabilities arise from the one loop

Task definitions (inherited from the earlier revisions):
- **binding(P):** P key–value pairs (distinct keys and values), QUERY, a key; answer the value. **Pair-correct:** on swap-twin sequences (identical except two values exchanged), score 1 only if both twins are answered correctly; a key-blind model scores 0.
- **distract(D):** 2 pairs, QUERY, key, D distractor tokens (blank or value, p = 0.5), an operator; answer (value + o) mod 8.
- **recall(D):** a symbol, D blanks, QUERY; answer the symbol.
- **chain(k):** 2 pairs, QUERY, key, k operators; answer (value + Σo) mod 8.
- **tp_heldout:** a symbol, blanks, QUERY, two of four fixed non-commuting permutations; trained without four permutation pairs, tested only on them.

**Threshold rule.** Thresholds come from what the mechanism predicts if the theory holds, not from the earlier best. Exact holding (a shut gate changes nothing) predicts near-ceiling: ≥ 0.95, and ≥ 0.90 at the longest condition. Generalization to unseen combinations or lengths is set at 0.8. Capabilities the earlier fabric already reached in distribution are set at 0.9–0.95, leaving room for seed variance on a harder, operator-free substrate. Every threshold is also at least the midpoint between the earlier best and 1.0. A threshold means: mean over ≥ 10 seeds at or above it, with ≥ 90% of seeds at or above it.

**Labels are names for tests.** "Decision", "internal thought", "logic" and "clean-up" in this table mean only the test in their row. Passing a row is evidence for that test, not for the broader capability its label names.

| Capability | Mechanism in the loop | Test and threshold [PRED] | Earlier best |
|---|---|---|---|
| memory | activity written into $S$ | binding(4) pair-correct ≥ 0.9; partial-cue reconstruction | 0.997 only with a supplied operator |
| context | $S$ and $m$ reshape $\Phi$ | same input, different response by history: role conflict ≥ 0.95 | 0.997 with a supplied state gate |
| **holding through distraction** | low surprise closes the write gate; $S$ persists while $z$ changes | distract(16) ≥ 0.95, distract(64) ≥ 0.90; recall 120 → 240 ≥ 0.95 | 0.50–0.57; 0.12–0.50; 0.00–0.76 |
| logic | induced operations (§4.1) | ≥ 4 distinct functions under one law, selected by slow state, on held-out inputs | — |
| **composition** | one induced operation's output is the next one's start state | chain(4) ≥ 0.9 and chain 1–2 → 4 ≥ 0.8; tp_heldout ≥ 0.8 | 0.99 / 0.35–0.52; 0.29–0.35 |
| clean-up [SPEC] | basins of nonlinear $\Phi$ on $W+S$ (§4.4), **if they exist** | conditional: if basins are found (fixed points with a basin radius above the noise level), chain(8) ≥ 0.9 and recovery from noise added mid-sequence; if not, the row is reported as a negative and §4.4 is resolved against the reduction | 0.13–0.52 |
| decision | activity settles into one basin | stable commitment from noisy, conflicting evidence vs a matched GRU | — |
| **internal thought** | $\Phi$ runs with no input over what $S$ holds | two-hop retrieval improves with 0 → 4 → 16 input-free steps, against baselines given the same steps; replayed content is decodable and causally used | — |

Regulation (the homeostatic term in $m$) is part of §4.3 and is monitored as boundedness and diversity of activity, not scored as a capability.

## 6. What is deliberately left out

**Oscillation, complex numbers and dense coupling are not part of the core.** They return only if a task shows they help; the exact real-valued equivalent is always run alongside. Registers, controllers, decision units, named neurotransmitters and anatomical blueprints are also not provided; if any appear, they appear as behavior shown by intervention.

## 7. The engineered reference

### 7.1 Architecture

A hand-built model of the same principle, used as the ceiling and the teacher. State $(p,\,M,\,T,\,c)$:

- **controller** $c_t=\mathrm{GRU}(c_{t-1},[e(x_t),s_t])$, with content-match features $s_t$ (is this token the current address? is something stored at this key?), emits gates $(\pi,\alpha,a,\lambda)=\sigma(W_gc_t+b_g)$;
- **address** $p_t=\mathrm{norm}((1-\pi)p_{t-1}+\pi\,k(x_t))$;
- **memory** $M_t=\lambda M_{t-1}+\alpha\,(v(x_t)-\lambda M_{t-1}p_t)\,p_t^{\top}$;
- **transform** $T_t=\exp(a\,\Omega(x_t))\,T_{t-1}$, $\Omega$ skew-symmetric per block, zero at init;
- **readout** $u=T_TM_Tp_T$, a few modern-Hopfield clean-up steps toward the value codes, decode by similarity.

Matched to the medium within 15% on parameters; state reals reported, with a state-matched arm.

### 7.2 Teacher protocol

- **Distillation on outputs only:** $\mathcal L=\mathcal L_{\text{task}}+\lambda(t)\,\mathrm{KL}(y_{\text{ref}}\,\Vert\,y_{\text{med}})$. Hidden states are never aligned, so no internal roles are imposed.
- **Schedule:** $\lambda$ falls linearly from 1 to 0 over the first half of training; the second half uses $\mathcal L_{\text{task}}$ only.
- **Surviving function:** measured at the end on the §5 tasks and thresholds, against (a) the same medium trained for the same steps without a teacher and (b) the reference. Credit requires beating (a) by **+0.10 absolute on the task's primary score, with the 95% paired-bootstrap CI of the difference above 0** [PLACEHOLDER, fixed at preregistration], **and** passing the causal tests of §8.4.
- **Fallback, not the main path.** The primary experiments use no teacher. Distillation is used only as a curriculum for tasks the untaught medium fails (expected: tp_heldout, chain(8)), and every taught result is reported beside its untaught twin.

## 8. Experiments

### 8.1 Mechanism ladder

| Arm | Contents |
|---|---|
| A0 | activity only: $z$ with fixed sparse $W$ |
| A1 | A0 + fast synapses $S$, Hebbian write ($\varepsilon$ replaced by $z_{t+1}$) |
| A2 | A1 with the delta write |
| A3 | A2 + modulators $m$ (step and smooth gate shapes) |
| R | engineered reference (§7.1); gated DeltaNet; a standard GRU; a dense-$W$ A3 (cost of locality) |

**What the dense-$W$ arm decides.** It tests whether locality is a cost or a free constraint. If dense-$W$ A3 matches A3, locality costs nothing and the requirement stands. If dense-$W$ A3 beats A3, surprise works better global than local, the locality requirement is doing harm, and kill criterion 2 applies.

Tasks: binding(P) with P ∈ {2, 4, 8} (pair-correct); interference variants with repeated keys; distract(D) with D ∈ {4, 16, 64}; recall at 2× the trained delay. ≥ 10 seeds for any claim; development seeds are never evidence.

**Matching rule (fixed before any run).** A0–A3 share the same number of units $N$ and the same encoder and decoder. Outer-loop learnable parameters ($W$, $\Phi$'s parameters, $\mu$, $\lambda$, $\eta$, decoder) are matched within 15% by adjusting encoder width, never $N$. $S$ is state, not parameters; state reals are reported for every arm, and an A0 arm with $N$ enlarged to match A1's total state is added so that "more state" cannot explain A1's gains. References are matched the same way.

**Readout constraints (no shortcuts).** The decoder $D$ is linear and reads only $z$ at the query step: no access to the trajectory, no recurrence of its own. Key–value pairings are drawn fresh per sequence, and capacity is tested beyond training: trained on P ≤ 4, evaluated at P = 6 and 8.

**Composition diagnostics.** On every chained task, $\lVert z\rVert$, $\lVert S\rVert$ and the one-step Jacobian's largest singular value are logged at each operator, so that a composition failure can be attributed to representation (states stay bounded, answers wrong) or to dynamical instability (norms or Jacobians drift before answers fail).

**Predictions [PRED]:** A0 stays at the key-blind ceiling, as nine earlier models did. A1 escapes it. A2 beats A1 on P = 8 and repeated keys. A3 beats A2 on distract(16/64) and doubled delay.

### 8.2 Epistemic rule

Results from the engineered reference and DeltaNet are never evidence that anything emerged. They are the ceiling against which the medium is compared.

### 8.3 The reduction test

The theory claims one loop. A loop predicts a specific ablation profile; separate mechanisms predict dissociations. Each ablation is run both acutely (at test) and retrained:

| Ablation | Predicted to fail together | Predicted to survive |
|---|---|---|
| no write ($\eta=0$) | memory, context-from-history, holding, composition, clean-up of stored items | single-step input–output mapping; boundedness |
| constant gate ($m$ fixed) | holding through distraction, doubled delay | memory and context on clean sequences |
| linearized $\Phi$ | clean-up, decision | memory, context, holding |
| lesion the $S$ entries that store item $i$ | recall of $i$ **and** clean-up of $i$ | recall and clean-up of other items |

**How the item lesion is targeted.** Because writes are explicit (§4.2), the entries that store item $i$ are identifiable without attribution methods: the lesion zeroes $\{S_{jk}:\ \eta(m_t)\,\varepsilon_{j,t+1}z_{k,t}\ne0\ \text{during item } i\text{'s presentation}\}$, ranked by the magnitude of that write, and applied after the sequence ends. A **matched random lesion** of the same number of entries and the same total magnitude, drawn from entries not written during item $i$, runs alongside.

**Lesion completeness.** A surviving clean-up counts against the reduction only if the lesion removed **≥ 90% of the total write magnitude attributable to item $i$** (including later writes that re-wrote item $i$'s entries). Below that, the result is inconclusive and the lesion is repeated with a larger target. If clean-up of $i$ survives a complete lesion while recall of $i$ fails, a second mechanism is doing clean-up and the reduction fails.

**What the linearized arm is.** It replaces $\phi$ with the identity and keeps the write rule's form unchanged (prediction through the now-linear $\Phi$). It is therefore also a DeltaNet-equivalent arm: the comparison with A3 tests the nonlinearity and, by construction, the reduction's clean-up and decision claims.

The last row of the table is the sharpest: if the same synapses that store an item also provide its basin, memory and clean-up are one structure.

### 8.4 Emergence tests

Required together before calling anything developed: a restricted decoder succeeds without doing the work itself; removing interactions hurts more than matched random lesions; the same causally identified structure serves several tasks; identical inputs produce different induced operations in different contexts (§4.1); intermediate results drive later computation without decoding; function returns after damage through the local laws; new tasks are learned without forgetting.

### 8.5 Kill criteria

1. **A1 and A2 fail to bind:** memory does not arise from local synaptic laws at this scale; the core concept is wrong or incomplete.
2. **A3 shows no gain over A2 on distractors**, or gains only with dense $W$: surprise gating is not what protects held content, or it cannot be local.
3. **Gated DeltaNet matches the medium on every test, including §8.4:** the medium is a known model in disguise, and the program says so.
4. **The ablations of §8.3 dissociate** (capabilities predicted to fail together come apart, or the item lesion spares clean-up): the "one loop" claim is false and the theory is a vocabulary, not a reduction. **This criterion tests the theory; the first three test the implementation.**

## 9. Open questions

Ordered by importance: items 1–5 decide the theory; 6–8 are implementation; 9–10 are speculative.

**Decisive for the theory**
1. **Step or smooth write gate?** "Write when surprised" and "write in proportion to surprise" behave differently under graded surprise.
2. **Is surprise the right write signal at all?** It protects against irrelevant input but starves predictable content that must be kept (§4.3). If the baseline write rate $\eta_0$ ends up doing most of the work, the gate is regulation rather than selection, and the theory's "surprise decides when to write" is wrong.
3. **Persistent surprise.** In a novel environment surprise is high at every step, the gate stays open and $S$ is overwritten continuously: the failure that ruined distractor holding before. Does the homeostatic term close the gate under sustained novelty, and at what cost to learning genuinely new content?
4. Do delta-written synapses in a saturating medium form usable basins (§4.4)?
5. Does composition generalize without supplied group structure? The SO(4) result says supplied structure alone is not enough; what training makes operators into stable, reusable functions?

**Implementation**
6. Can surprise stay local and still tell relevant from irrelevant input, at acceptable cost from sparsity?
7. What is the smallest unit for which the loop works: a scalar, a 2D rotation, a small vector?
8. How many timescales are needed: is $z$/$S$/$W$ enough?

**Speculative**
9. When internal activity runs with no input, does it produce useful new computation or only replay?
10. At what point, if ever, does the medium's prediction of itself become a model it can act on?
