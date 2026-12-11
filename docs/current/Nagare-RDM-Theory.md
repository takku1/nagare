# Nagare: a theory of emergent computation through reflexive dynamical media

> **Activity shapes the medium. The medium shapes activity.** Memory as structure, context as dynamics, holding as emphasis, cognition as organization.

Status: **core theory, one living document (no version forks), not a specification.** Last consolidated: 2026-12-11. Current core: **N1s at N = 128** (§4.0: delta write, now-key with a learned sample-and-hold gate, symbol recommit), which passes G1–G4 on all 3 dev seeds; benchmarks and baselines in §4.0; the derivation D5 and arms N4–N6 (input-gated plasticity, input-keyed fast synapses, random graph, bilinear transition) are under test. Report: `Nagare-Core-Report.md`. Earlier sections (§4.1–§4.6, §9–§12) are the development record that led here and are marked where superseded. Pre-core companions (OIF, RDM-01 development report, Held Present, Sprint 3 review) are archived in `../archive/2026-12-11-pre-core-nagare/`; the DFO track in `../archive/2026-12-11-dfo-v0.5/`. Self-contained: earlier results and task definitions are restated here.

| Level | Name |
|---|---|
| research project | **Nagare** (流れ, flow) |
| theory | Reflexive Dynamical Medium (RDM) theory |
| first implementation | **RDM-01** (`nagare/rdm/medium.py`, every arm) |
| current core | **RDM-01b**, reference arm **N1s at N = 128** (`nagare/rdm/core.py`, sparse; parity-tested against RDM-01); law in §4.0 |
| engineered reference | HPT, the Held Present Transformer (§7; `brain/traditional-ai/`) |
| larger system it may serve | BrainOS (untouched) |

Names are working names. Prior use of "reflexive dynamical medium" in the literature has not been checked.

**Principles are frozen; equations are not.** Each equation is one candidate form of a principle and can be replaced.

**Labels.**
- [BIO] established biological observation; [MODEL] supported computational model.
- [DERIVED] follows from the stated equations.
- [UCA+] / [UCA−] earlier UCA success / failure.
- [DEV] RDM-01 development result: seeds 100–102, never evidence.
- [PRED] untested prediction; [SPEC] speculation.

**Reader map.**

| Reader | Sections |
|---|---|
| neuroscientist | §1, §2, §4.4, §11 |
| ML researcher | §1, §3, §4, §7, §8, §12 |
| deciding whether to pursue it | §1, §4.4, §8.5, §9, §12 |

---

## 1. The core concept

An intelligent medium writes its own activity into slower state and reads that state back as the conditions of its next activity. How strongly it writes is set by two different signals: **how much it can still learn** (surprise, for learning writes) and **how much it will need what it has** (relevance, for holding writes).

```
            writes: gain = learnability (learning) + relevance (holding)
 fast activity  ───────────────────────────────────►  slower state
      ▲                                                     │
      └───────────────── shapes dynamics ───────────────────┘
                     (read back as parameters)
```

The same slow state is **memory** seen from the write side (it records what activity did) and **context** seen from the read side (it sets how activity unfolds). Development split a third face into four capabilities that fail separately: **storage** (is the item in $S$), **addressing** (does a key retrieve it), **selection** (with no key, is the right stored item the one used) and **utilization** (is the operation applied to it). RDM-01 has the first, second and fourth. Selection was the open problem of RDM-01 (§4.4): the medium's own mark of the current item is a weak synaptic bias that works for two stored pairs and fails beyond that. Re-storing the current item under a learned key that means "now" (the core, §4.0) lifts selection at low P (0.94–0.99 at P = 2, 0.76–0.93 at P = 4 [DEV]); it still falls with P (0.40 at P = 8), and it is a supplied mechanism with learned regulation. The open problems are now held-out composition in a jointly trained model, release residue, and regulation without a teacher (§4.0).

The theory has two ingredients: **this loop**, and **a nonlinear medium** for it to run in. The claim is a **reduction**: memory, context, holding, composition, clean-up and decision are this one loop in this one medium, not several mechanisms sharing a vocabulary. §8.3 states the test that would show the reduction false, and §8.5 separates it from the weaker claims that survive if it fails.

Seen from outside, the medium $X_t=(z_t,S_t,m_t,W)$ is one ordinary dynamical system $X_{t+1}=\mathcal F_\theta(X_t,u_t)$. What makes it reflexive is internal: its components run at different rates, and each slower one sets the transition law the faster ones experience.

### 1.1 A plastic transition kernel

The medium computes no probabilities, yet it has a probabilistic description. With any uncertainty in initial state, input or internal noise, the full state is a distribution that evolves under one **fixed** law:

$$p_{t+1}(X')=\int K_\theta(X'\mid X,u_t)\,p_t(X)\,dX,\qquad X_t=(z_t,S_t,m_{t-1},\bar a_{t-1}).$$

The fast state's own kernel is obtained by conditioning on the slow state: $K_{S_t,m_{t-1}}(z'\mid z,u)=\mathcal N\big(z';\Phi(z,u;W+S_t,m_{t-1}),\sigma^2I\big)$ under Gaussian internal noise. In an ordinary recurrent network that kernel is fixed for a given input. Here $S_t$ and $m_{t-1}$ are written by the activity itself, so **the effective fast-state kernel is a function of the episode's history** while $K_\theta$ stays fixed [DERIVED]. The fast state alone is not Markov; $X$ is.

One consequence matters for holding. Results about fixed dynamics (that a linear time-invariant memory cannot both hold through distraction and update quickly, §4.4) do not bind this medium: its effective dynamics are input-dependent by construction. That is why RDM-01 can hold without a dedicated gate module.

The same medium must produce three regimes, each a property of $K$ rather than a module:

| Regime | Kernel property | Test |
|---|---|---|
| exact | $K$ concentrates along one trajectory (contracting, low spread) | rule tasks at ceiling under noise |
| multi-hypothesis | $K$ keeps several configurations reachable until evidence separates them | evidence task (§5): confidence tracks the ideal observer |
| commitment | the reachable set collapses to one configuration that persists | decision row (§5, §4.5) |

**Caveats, enforced in tests.** Exactness is not contraction, uncertainty is not activation magnitude, and commitment is not a static fixed point (§4.5). Closeness to an attractor is not a calibrated probability: calibration is measured, never assumed.

## 2. Where this comes from in the brain

The brain repeats one pattern at every timescale: a fast process leaves a trace in a slower one, which then changes the fast process. Nothing in this list is a module.

| Fast process | Slower trace | Read back as | Status |
|---|---|---|---|
| spiking | short-term facilitation and depression (100 ms – s) | which inputs a neuron responds to next; items held through silent delays | [BIO] facilitation; [MODEL] activity-silent working memory |
| co-activity | fast Hebbian change in hippocampal synapses (s) | pattern completion from a partial cue | [BIO] |
| co-activity + a modulatory third factor | long-term potentiation (min – days) | persistent connectivity | [BIO] third-factor gating, tied to novelty, surprise or reward |
| novelty, uncertainty, reward | neuromodulator tone (s – min) | learning rate, gain, encoding vs retrieval mode | [BIO] effects; [MODEL] encoding/retrieval switch |
| activity level | homeostatic scaling, intrinsic excitability (h) | gain and threshold | [BIO] |
| waking experience | replay into cortex (sleep) | slow structured knowledge | [BIO] replay; [MODEL] complementary learning systems |

Two psychological accounts sit closest to what RDM-01 turned out to do (§4.4):
- **Working memory as activated long-term memory** (Cowan's embedded processes; Oberauer's region of direct access). The held item is a privileged part of storage, not a copy in a buffer.
- **Activity-silent working memory** (Mongillo, Barak & Tsodyks 2008). Items are carried by short-term synaptic change and reactivated by a nonspecific readout.

**Sources** (full entries and verification status in `brain/sources.md`):

| Topic | Sources | Background in `brain/` |
|---|---|---|
| facilitation and depression | Tsodyks & Markram 1997; Abbott & Regehr 2004 | `01-neuroscience/03-synapses.md` |
| third-factor plasticity | Frémaux & Gerstner 2016 | `03-math-models/04-plasticity-rules.md` |
| homeostatic scaling | Turrigiano et al. 1998 | |
| replay and complementary learning systems | McClelland, McNaughton & O'Reilly 1995 | `01-neuroscience/09-hippocampus-and-memory.md` |
| intrinsic-timescale hierarchy | Murray et al. 2014 | `04-reference/timescales.md` |
| attractor basins | Hopfield 1982 | `03-math-models/09-attractor-networks.md` |
| embedded processes | Cowan 1999 | `cognitive-psychology/02-working-memory/` |

## 3. Why the earlier revisions point the same way

Revisions 12–16 built a recurrent fabric of complex oscillators with dense learned coupling, a context register, a gated query register, explicit bind/unbind and learned rotations of the held query. Models had ≈ 7,300 parameters. Tasks used 8 value tokens, 8 key tokens, a blank, a query token and 4 operators.

**Successes [UCA+]:**
- **Binding.** Explicit, invertible bind/unbind gave pair-correct 0.997, against ≈ 0.41 for nine models without it. Real-valued, dynamics-free and coupling-free versions matched it.
- **Role conflict.** Gates that see the current state solved same-token-different-role: 0.997, against 0.64–0.77 for token-only gates.
- **Chains.** Rotating the held query with each operator solved chains of four (0.994–0.999), mostly because of the rotation itself.
- **Coupling.** Dense coupling and oscillation could be removed without loss, yet cost 85–95% of the compute.

**Failures [UCA−]:**
- **Distractors overwrote the held query:** 0.50–0.57 at 16 distractors, 0.12–0.50 at 64.
- **Long chains:** chain8 0.13–0.52; chain16 ≈ 0.10.
- **Unseen operator combinations:** 0.23–0.35, against 1.000 in distribution. Giving operators a non-commuting group (SO(4)) did not help: the right algebra is necessary, not sufficient.
- **Doubled delay:** 0.00–0.76.

**Reading.** Every success was something written into a slow variable and read back. Every failure was content kept only in fast activity, where new input overwrites it. The slow coupling, learned over training but never written within a sequence, did nothing. The SO(4) result adds a second lesson: operators of the right *form* are not learned *operations*. §4.1 makes "operation" a definition with a test.

## 4. The model

> **Current form (RDM-01b, 2026-12-11): §4.0 below.** §4.1–§4.6 keep the RDM-01 law and its derivations (modulators, surprise gain), which the data has since narrowed: §4.0 says which terms survived, which were removed, and what each new term is derived from.

### 4.0 The core law, rebuilt from the measurements

**State.** Activity $z_t\in\mathbb R^N$ and fast synapses $S_t$ on the $8N$ edges of a fixed local graph $A$ (ring, in-degree 8): $N=128$ and 1,024 edges in the reference (1,152 evolving reals per sequence, 4.5 KiB in fp32, no separate content buffer); $N=64$ and 512 edges in the development record. Nothing else evolves: the modulators $m$ and activity average $\bar a$ of §4 are gone from the core (the surprise gain they computed blocked holding writes, §4.3, and A3d learned nothing from them). One learned pattern $c\in\mathbb R^N$, the **now-key**, addresses one association in $S$ that means "current". Notation: $M_t=(W+S_t)\odot A$, drive $d_t=E[x_t]$ (0 on NULL steps), slot $h_t=M_tc$.

**One step.**
$$g_t=\Gamma\big(v^\top d_t+u^\top z_t+c_0\big)\qquad z_{t+1}=\tanh\!\big(a\odot z_t+M_tz_t+d_t+\beta(1-g_t)h_t+b\big)$$
$$\varepsilon_t=d_t-M_tz_t,\qquad S'=\lambda\odot S_t+\eta\,\frac{\varepsilon_t z_t^{\top}}{1+\sum_{k\in\mathcal N(i)}z_{t,k}^2}\odot A$$
$$S_{t+1}=S'+g_t\,\rho\,\frac{\big(r_{t+1}-(W+S')\odot A\,c\big)\,c^{\top}}{\max\!\big(\epsilon_c,\sum_{k\in\mathcal N(i)}c_k^2\big)}\odot A,\qquad r_{t+1}=\begin{cases}z_{t+1}&\text{state recommit (N1, N2)}\\E_{\text{val}}^{\top}\,\mathrm{softmax}(Uz_{t+1})&\text{symbol recommit (N1s, N3)}\end{cases}$$
Readout $y=Uz_{T+1}$. $\Gamma=\sigma$ (soft gate: N1, N1s) or the unit step with a sigmoid surrogate gradient (latch: N2, N3). Arms with a drive delay line (N2t, N1st) add $\sum_{k=1}^{K}w_k^\top d_{t-k}$ to the gate's argument. Diagnostic arms with write protection (N1p, N1sp) replace the ordinary increment of row $i$ by its projection off $c_i=c_{\mathcal N(i)}$: $\Delta s_i^\perp=\Delta s_i-\frac{\Delta s_i^\top c_i}{\max(\epsilon_c,\lVert c_i\rVert^2)}c_i$, so $(\Delta s_i^\perp)^\top c_i=0$ whenever $\lVert c_i\rVert^2\ge\epsilon_c$. $\epsilon_c=10^{-2}$. **Reference arm: N1s** (soft gate, symbol recommit), the engineered computational reference, not the final form of Nagare.

**What each term is for, and the measurement that put it there.**

| Term | Requirement it meets | Forced by [DEV] |
|---|---|---|
| delta write $\eta\varepsilon z^\top$, NLMS per row | storage and addressing | binds 1.000 at P = 8; the write rule, not the state, does it (A0@576 fails) |
| re-store under $c$ and read back | **selection**: which stored item is current | A2's emergent pointer collapses to $1/P$ from P = 3; the now-key lifts it to 0.96 / 0.77 / 0.40 at P = 2 / 4 / 8 |
| one gate opens the write and closes the read | **release** | with the read on while writing, the old item survives through the read's loop gain (§4.4 derivation); A2G's slot switches |
| binary gate $\Gamma$ = step (N2) | exact hold and release *of the slot write alone* | D2 below: refuted as an architecture, kept as a no-teacher variant |
| symbol recommit (N1s, N3) | **reusable intermediates** (a sufficient route, not the only one) | D3 below |
| learned gate, taught by oracle fading | **relevance without labels at evaluation** | learned gates fail untaught at 1,500 steps (0.56); fading gives reselection 0.82–0.90 / 0.06–0.15 vs 0.37–0.75 / 0.24–0.63 untaught |

**Locality, stated exactly.** Plasticity is local: each row of $S$ is written from its own error, its own presynaptic neighbours and its own now-pattern entries. The gate is **not** local: $g_t$ is one scalar read from the whole drive and activity. The core is "local plasticity under one global regulator", and claims of locality apply to the write law only.

**Stability, stated exactly.** For an isolated write with fixed presynaptic activity, the NLMS row update contracts the row's error by $1-\eta\lVert z_{\mathcal N(i)}\rVert^2/(1+\lVert z_{\mathcal N(i)}\rVert^2)$, so it contracts for $0<\eta<2$. $\eta=\mathrm{softplus}(\cdot)$ is not bounded by construction; trained values are 0.50–0.64 on all 12 checkpoints, and the suite reports and checks $\eta<2$ for every run. The slot write changes $h_i$ by exactly $g\rho\,(r-h)_i$ **when the row energy $\lVert c_{\mathcal N(i)}\rVert^2\ge\epsilon_c$**; below the floor it changes $h_i$ by the fraction $g\rho\lVert c_{\mathcal N(i)}\rVert^2/\epsilon_c<g\rho$, and its synapse change is bounded by $g\rho\,|r-h|_i/\sqrt{\epsilon_c}$. Trained rows have $\lVert c_{\mathcal N(i)}\rVert^2\ge0.026>\epsilon_c$ on all 12 checkpoints, so the identity is exact in practice (amplification ≤ 6×).

**D1. Re-storing works where the emergent tag did not [DERIVED + DEV; an intervention that succeeded, not a proof that it is necessary].** The emergent pointer is a diffuse bias of about 0.12 in favour of the queried pair at P = 2 and none at P = 6 (§4.4), and the competition model predicts its decay too optimistically. A dedicated association under $c$ is written by the same delta rule with error $r-h$, so for an isolated write it converges to the current item independently of $P$; what remains P-dependent is crosstalk, proportional to $c$'s overlap with stored keys. Measured: selection still falls with $P$ (0.96 → 0.40 at P = 8, beyond training), as crosstalk predicts. Nothing here shows that selection *requires* a dedicated association: a stronger emergent pointer, a different medium (RDM-02) or a different read could also do it. D1 says only that this one does.

**D2. The slot write is exact only for a binary gate; the medium is not [DERIVED for the isolated write; architectural prediction refuted].** Per row, $h\leftarrow(1-\rho g_t)h+\rho g_t r_{t+1}$. After a switch window $W$ the fraction of the old item left is $R=\prod_{t\in W}(1-\rho g_t)$; while holding through $D$ steps outside windows the fraction kept is $K=\prod_{t\notin W}(1-\rho g_t)$. Release to residue $\epsilon$ needs $\sum_W-\ln(1-\rho g_t)\ge\ln(1/\epsilon)$; holding to $1-\epsilon$ needs $\sum_{\bar W}\rho g_t\lesssim\epsilon$. A smooth gate trained by gradient settles between the two. Measured on N1 (`experiments/release_probe.py`): the gate is a one-step pulse whose peak is 0.23–0.96 by seed, it leaks 0.03–0.20 between windows, the slot after the second window holds $a=0.10$–$0.13$ of the old item, and trials with above-median residue go stale at 0.09–0.12 against 0.01 below the median. The seed with the largest leak (0.20) has the worst stale rate (0.20). With $\Gamma\in\{0,1\}$ and $\rho\to1$, $R=0$ after one open step and $K=1$ while closed: the latch of HP-D P3, which meets the hold criterion exactly and fails only through gate errors. **Prediction:** N2 lowers stale toward 0 and keeps selection; any residue becomes a gate-timing error, visible in the gate trace. **Result: refuted.** N2 (binary gate) leaves reselection where N1 has it (0.83–0.88 correct / 0.07–0.16 stale vs 0.79–0.91 / 0.05–0.13) and costs selection (P = 4: 0.49–0.67 vs 0.71–0.83). The residue is therefore not gate softness alone; the remaining candidate is the base medium's own pointer (A2 alone perseverates 0.68), which the slot cannot erase. The soft gate stays the default.

*What the refutation means.* The isolated derivation stands: $\rho g_t=1$ replaces and $g_t=0$ preserves *the slot write*. The prediction failed because the slot is not the only process acting on those synapses. Per row, one step changes the slot by $\Delta h_i=\underbrace{(\lambda_i-1)\,s_i^\top c_i}_{\text{retention}}+\underbrace{\Delta s_i^\top c_i}_{\text{ordinary write}}+\underbrace{g\rho\,(r-h')_i}_{\text{slot write}}$, and a closed latch stops only the third term. In the other direction, overwriting the slot does not erase the old item's footprint in the pairs the ordinary write stored, which is where A2's own pointer lives (§4.4). Two functional associations share one synaptic substrate, and the question becomes whether they can do so without destructive interference. **Diagnostic (designed, not part of the reference):** N1p / N1sp project the ordinary write off $c_i$, which zeroes the second term exactly (unit-tested). If stale answers fall under protection, ordinary-write interference is a cause; if not, the residue is the old footprint outside the slot. Result: see §4.0 *Diagnostics*.

**D3. Reusable composition needs functionally equivalent intermediates; a canonical code is one sufficient way to get them [DERIVED; measured by intermediate transplant].** Let the slot after operator $a$ on value $v$ hold $\phi_a(v)$, and let op_b be learned as a map $F_b$ on slot contents seen in training. Generalizing to an unseen pair $(a,b)$ requires $F_b(\phi_a(v))=b(a(v))$ for $\phi_a$ never paired with $b$, The general requirement is functional equivalence: with $D$ the readout's interpretation of a state, $D(F_b(h))=b(D(h))$ for every reachable intermediate $h$, so states that mean the same value must be *treated* the same by every later operator. Different physical states may encode one value, provided the operators cannot tell them apart. A canonical code, $\phi_a(v)=\psi(a(v))$, removes the history dependence: every reachable intermediate for value $w$ is the single state $\psi(w)$, so equivalence reduces to learning $F_b$ correctly on the $|V|$ canonical states, each of which *is* seen in training with every operator (through single-operator trials). It does not by itself make $F_b$ correct, and it is not necessary. Measured (`experiments/transplant_mid.py`): swapping the full state at op_b makes the output follow $b_R(\text{int}_D)$ 0.98 of the time when $(a_D,b_R)$ is a trained pair but 0.41–0.47 when it is not; a donor with the *same* intermediate reached by a different $(v,a)$ gives 0.80, not the intact 0.98. So in N1 the intermediate is not functionally equivalent across producing operators: $F_b$ treats $\phi_a(v)$ and $\phi_{a'}(v')$ differently even when $a(v)=a'(v')$. The intermediate lives in $S$ (resetting $z$ at op_b costs little, 0.98 → 0.72–0.78; resetting the slot costs most, → 0.37–0.42). Supervising single operators does not fix it (held-out 0.44–0.54 vs 0.41–0.46). The medium has no item basins (§4.5) to canonicalize a state by itself, so the core writes the slot through the decoder: $r=E_{\text{val}}^\top\mathrm{softmax}(Uz)$, a latent → symbol → latent loop. It pushes toward a canonical code but does not enforce one (two different softmax distributions over the same argmax give different $r$). It is an engineered reference for functional equivalence; the long-term question is whether the medium can reach that equivalence without a designated vocabulary decoder. **Prediction:** with recommit after each operator, held-out accuracy approaches (single-step accuracy)², and the held-cross transplant follows the donor's intermediate. **Result: confirmed when all three parts are present** (symbol recommit, a teacher marking the recommit after op_a, single-operator trials in training). N3 then gives held-out 0.79 / 0.98 / 0.91 by seed (in distribution 0.92–0.99), and the transplant shows a reusable intermediate: the full-state swap follows the donor on unseen cross pairs 0.81–0.98 (N1: 0.41–0.47), a same-intermediate donor gives intact accuracy (0.87–0.99), and the slot alone carries it equally for trained and unseen pairs (0.53–0.79). Any part missing: 0.41–0.73. **Cost:** this is a designed clean-up through the decoder; it counts against H4 and is reported as such.

**D4. The D = 0 failure is removed by delay diversity in training [DEV; cause not fully isolated].** Trained at D = 16 only, every arm fails at D = 0, including A2 without any now-key (0.48–0.52 at P = 2). The now-key's write window and gated read add a specific hazard (the operator can arrive while the read is closed), but the A2 result shows the dominant cause is the single training delay. **Prediction:** training over D ∈ {0, 4, 16, 32} (`distractPDmix`, `reselectDmix`) removes the D = 0 failure; a residual gap at D = 0 for N2/N3 relative to N0 would be the gated-read hazard. **Result: confirmed, and stronger than predicted.** N1 trained on mixed delays reaches selection 1.00 / 0.99 at P = 2 / 4 at D = 0, 1.00 / 0.88–0.94 at D = 16 and 0.98–0.99 at D = 64 (fixed-delay N1: 0.96 / 0.77 at D = 16, ≈ 0.58 at D = 0). Delay diversity also lifts P = 4 by about 0.15. This shows the fix, not the mechanism: the mixed-delay runs change the training distribution and the training length together, and no run separates the single-delay explanation from the gated-read hazard at D = 0.

**One checkpoint, every gate [DEV, 2026-12-11].** Phase 1 fading on mixed delays, then 6,000 steps of 50% `reselectDmix` and 50% composition (single operators + pairs) with the teacher also marking the step after op_a (`experiments/unified.py`, mix `singleT`). Composition here is measured on `bindperm2g` (two operators), not the suite's `bindpermg`.

| Arm | Selection P2/P4 (D16) | D0 / D64 | Reselection correct/stale | Presence | Composition in/held | All gates |
|---|---|---|---|---|---|---|
| N1s (soft gate + symbol recommit) | 0.94–0.97 / 0.76–0.87 | 0.97–0.99 / 0.91–0.96 | 0.77–0.85 / 0.07–0.10 | 0.84–0.94 | 0.80–0.90 / 0.47–0.54 | **2 of 3 seeds** (s100 misses correct 0.77 and held 0.47) |
| N1 (state recommit) | 0.95–0.99 / 0.84–0.89 | 1.00 / 0.94–0.98 | 0.74–0.80 / 0.08–0.11 | 0.89–0.93 | 0.49–0.66 / 0.24–0.38 | 0 of 3 (composition) |
| N3 (latch + symbol) | 0.51–0.96 / 0.27–0.83 | | 0.51–0.92 / 0.06–0.49 | 0.51–0.95 | 0.43–0.60 / 0.21–0.25 | 0 of 3 (s101 collapses) |
| N0 (no now-key) | 0.65–0.67 / 0.35–0.37 | | 0.45–0.57 / 0.41–0.53 | – | 0.29–0.34 / 0.19–0.20 | 0 of 3 |

The symbol recommit is what moves held-out composition in a joint model (N1 → N1s: 0.24–0.38 → 0.47–0.54), and it does so without losing selection or reselection. The latch does not survive joint training. **No-teacher check:** with the teacher removed entirely, N2 learns the gate on 2 of 3 seeds (N1: 1 of 3), and the gate delay line (N2t) does not help (reselection stale 0.29–0.51), so D2's latch has a small learnability benefit and the delay-line hypothesis is refuted.

**Diagnostics of the joint-training gap [DEV, 2026-12-11; N1s unless named].** Composition trained alone reaches held-out 0.96–0.98 (`compose.py`, `N1s:qa:composemix`, 2,500 steps from scratch), so the architecture composes and the joint gap (0.47–0.54) comes from training. What each test showed:

| Test | Result | Verdict |
|---|---|---|
| longer phase 2 (10,000 steps) | in-distribution 0.83–0.92, held-out 0.31–0.51 | more of this budget does not help generalization |
| trajectory, held-out every 1,000 steps (measurement only) | held-out tracks in-distribution at about 0.4× from the first measurable point; no early peak | no late memorization takeover: the joint regime learns pair-specific composition from the start |
| gradient cosines between families, per parameter group, at the end point | N1s 0.00 to +0.24 on all groups | no systematic first-order conflict at the end point (not a test of conflict along the path) |
| gate at each event | after op_a not above baseline in 2 of 3 seeds (0.13 vs 0.17; 0.27 vs 0.30) | the recommit is often not timed |
| gate reads 2 past drives (N1st) | held-out 0.21–0.41 | timing information at the gate does not fix it |
| ordinary writes kept off the slot (N1p suite; N1sp joint) | stale 0.07–0.24 (N1 0.05–0.13); joint 0.05–0.09 with held-out 0.36–0.44 | ordinary-write interference is not the main cause of stale answers |
| joint from scratch, all three families | 1 of 3 seeds trains (held-out 0.22–0.39) | unstable |
| composition first, then reselection + composition (cfT) | held-out 0.89–0.92 kept; selection P2 D16 0.54–0.79, reselection 0.43–0.56 | composition survives; delayed holding is not learned |
| composition first, then all three (cfjT) | held-out 0.34–0.66; reselection 0.43–0.49 | both degrade |
| composition first, then faded distraction, then joint (cfdT) | held-out 0.35–0.68; reselection 0.77–0.91 / 0.01–0.14 | the later distraction phase overwrites composition |

**Reading.** The capabilities compete for the same parameters in this 64-unit core: whichever is trained last or more is kept, and no schedule tried reaches both at threshold on all seeds. Gradient direction at the end point does not show it, so the competition is in what the shared representation can hold at once, not in opposed gradients. **Defect found:** initial weights were unseeded in `suite.py` and `unified.py` before 2026-12-11, so earlier per-seed numbers are single draws that cannot be reproduced exactly; both now seed the initialization.

**Capacity decides it [DEV, 2026-12-11].** The same N1s and the same schedules at =128$ (in-degree 8 kept, so 1,024 edges; `NAGARE_UNITS=128`):

| Schedule | Selection P2/P4 D16 | D0 / D64 | Reselection correct/stale | Presence | Composition in/held | All gates |
|---|---|---|---|---|---|---|
| singleT, N = 128 | 1.00 / 0.99–1.00 | 1.00 / 1.00 | 0.98 / 0.00–0.01 | 1.00 | 0.93–1.00 / 0.58–0.81 | **3 of 3 seeds** |
| cfT, N = 128 | 0.89–0.99 / 0.78–0.98 | 1.00 / 0.89–0.99 | 0.76–0.93 / 0.02–0.11 | 0.84–0.99 | 1.00 / 0.89–0.96 | 2 of 3 (s102 reselection) |
| singleT, N = 64 (for comparison) | 0.94–0.97 / 0.76–0.87 | 0.97–0.99 / 0.91–0.96 | 0.77–0.85 / 0.07–0.10 | 0.84–0.94 | 0.80–0.90 / 0.47–0.54 | 2 of 3 |

**Leading supported explanation, pending controls:** the competition measured above is a capacity limit of the 64-unit core (doubling $N$ also doubles synapses, parameters and compute and changes the graph, so the controls in *Capacity controls* below separate units from synapses): at 128 units one checkpoint holds selection, delay robustness, release, presence and held-out composition together on every development seed, and the held-cross transplant follows the donor's intermediate 0.59–0.83, so the composition is through a reusable intermediate. Limits: three development seeds; the held-out operator pairs have guided these changes, so confirmation needs operator pairs or permutation sets not used in development; doubling $ doubles state and FLOPs, which a matched baseline must also receive (H3); composition is scored on `bindperm2g`.

**Capacity controls and baselines [DEV, corrected seeding, same `singleT` data and budget].**

| Model | State reals | Selection P4 D16 | Reselection correct/stale | Held-out composition | All gates |
|---|---|---|---|---|---|
| N1s, N = 64, d = 8 (512 edges) | 576 | 0.74–0.90 | 0.80–0.89 / 0.04–0.10 | 0.24–0.41 | 0 of 3 |
| N1s, N = 64, d = 16 (1,024 edges) | 1,088 | 0.95–0.99 | 0.92–0.98 / 0.00–0.03 | 0.15–0.34 | 0 of 3 |
| N1s, N = 96, d = 8 (768 edges) | 864 | 0.97–0.99 | 0.92–0.95 / 0.01–0.03 | 0.57–0.68 | **3 of 3** |
| N1s, N = 128, d = 8 (1,024 edges) | 1,152 | 0.99–1.00 | 0.98 / 0.00–0.01 | 0.58–0.81 | **3 of 3** |
| Gated DeltaNet, 1 layer, =32$ (21.6k params) | 1,024 | 1.00 | 1.00 / 0.00 | 0.23–0.47 | 0 of 3 (composition) |
| Gated DeltaNet, 2 layers | 2,048 | 1.00 | 1.00 / 0.00 | 0.18–0.48 | 0 of 3 |
| GRU, 64 hidden (27k params) | 64 | 0.25–0.41 | 0.51–0.78 / 0.22–0.49 | 0.39–0.76 | 0 of 3 |
| GRU, 128 hidden (103k params) | 128 | 0.26–0.59 | 0.49–0.96 / 0.04–0.51 | 0.48–0.94 | 0 of 3 (one seed misses only P4 0.59) |

**Reading.** (1) Capacity splits in two. Synapses buy selection and release: doubling in-degree at N = 64 lifts P4 to 0.95–0.99 and stale to ≤ 0.03, and leaves composition where it was. Units buy composition: N = 96 with fewer synapses than the d = 16 control composes at 0.57–0.68. Composition scales with the dimension of activity and readout, where the symbol recommit and the operator maps live; storage and selection scale with the synaptic store. (2) **Gated DeltaNet at matched state and parameters is better than N1s at selection and release** (perfect, with no teacher) and worse at held-out composition (0.18–0.48 vs 0.58–0.81). (3) GRUs are unstable across seeds, but one GRU-128 seed composes at 0.94. The N1s advantage is therefore limited to held-out composition in a jointly trained model, and it uses a supplied clean-up and a training teacher the baselines did not get.

**Benchmarks [DEV, seed 100, `bench/run.py`; identical generated data for every model].** Group word problem (Merrill et al. 2024; DeltaProduct, Siems et al. 2025): running product at every position, length curriculum 2 → 64 over half of 6,000 steps, test at 64 / 128 / 256. MQAR (Zoology Algorithm 1): vocabulary 256, length 64, 3,000 steps.

| Model | S3 token acc. T64 / T256 | S5 | MQAR kv 8 / kv 16 (query acc.) |
|---|---|---|---|
| GRU 64 | **1.00 / 1.00** | chance | 0.08 / 0.14 |
| LSTM 64 | **1.00 / 1.00** | chance | – |
| Transformer, 2 layers, d 64 | 0.23 / 0.18 | chance | **1.00 / 1.00** |
| Gated DeltaNet, 2 layers | 0.23 / 0.18 | chance | **1.00 / 1.00** |
| Gated DeltaNet, 1 layer | – | – | 0.01 / 0.01 |
| N1 / N1s, N = 128 | 0.18 / 0.17 (chance) | chance | 0.10–0.10 / 0.15 |

S5 is at chance for every model at this budget (published S5 results use ~10⁹ examples), so it is not yet a usable benchmark here. **Diagnosis of Nagare's two failures, from the law:** (1) *state tracking* needs global mixing every step; on a ring of in-degree 8 information moves 4 units per step, so the running product cannot form in the activity (dense GRU/LSTM solve S3 exactly); (2) *recall* needs the same key at storage and query; the core keys its fast synapses by the recurrent state $, which differs between the pair and the query because the history differs, while the winners key by the local token. Arms that test these: N4 (input-gated rate and retention), N5r (random constant-degree graph, diameter ~ log N), N5k (fast synapses keyed by the input drive: read $(S\odot A)\,d_t$, write $\eta\,\big(d_t-(S\odot A)\,d_{t-1}\big)\,d_{t-1}^\top$), N5 (all three).

**D5. Recommit turns length generalization into a finite table [DERIVED; prediction stated before the runs].** Let the state after step $t$ be the recommitted slot $h_t=E_{\text{val}}^\top p_t$ with $p_t=\mathrm{softmax}(Uz_{t+1})$, and let one step compute $p_{t+1}=\Phi(h_t,x_{t+1})$. Write $e_s=E_{\text{val}}^\top\delta_s$ for the code of symbol $s$ and $\tau(s,x)$ for the true transition (for a group word problem $\tau(s,x)=x\cdot s$). Suppose (i) *table correctness*: $\arg\max\Phi(e_s,x)=\tau(s,x)$ for every pair $(s,x)$, and (ii) *contraction*: $\lVert\Phi(e_s+\delta,x)-\Phi(e_s,x)\rVert\le L\lVert\delta\rVert$ with the softmax margin $\mu$ such that $\lVert h-e_s\rVert\le\epsilon$ implies $\lVert E_{\text{val}}^\top\Phi(h,x)-e_{\tau(s,x)}\rVert\le\epsilon$ whenever $L\epsilon<\mu$. Then by induction on $t$, $\arg\max p_t=\tau(\dots\tau(\tau(s_0,x_1),x_2)\dots,x_t)$ **for every length $t$**: each step re-centres the state within $\epsilon$ of a symbol code, so errors do not accumulate. The training requirement is only (i) on $|V|\times|X|$ pairs, all of which occur at length 2. Without recommit (a continuous recurrence) the deviation obeys $\delta_{t+1}\le L\delta_t+\nu$ and generalization in length needs $L<1$ on the whole reachable set, which gradient training at length $T$ does not enforce. *What the medium must supply:* (i) needs a transition that can express an arbitrary table of state × input; an additive update $\tanh(Ah+Bd+c)$ composed with a linear readout realizes only tables that are threshold functions of $(h,d)$, while the rank-$r$ bilinear term $Q[(P_hh)\odot(P_dd)]$ realizes any table of rank $\le r$ (a group table over $|G|$ elements in the regular representation has rank $\le|G|$; through the readout's nonlinearity far less suffices). And the read must be open while the state is rewritten, which the sample-and-hold gate forbids, hence a separate read gate. **Arms:** N6s = N1s + bilinear (rank 64) + read gate; N6 = N6s + input-gated plasticity, input-keyed fast synapses and a random graph. **Predictions:** N6/N6s solve S3 and A5 at train length 64 and keep the same accuracy at 256 and 512; GRU/LSTM, which solve S3 at 256, degrade at longer lengths or on A5; MQAR improves only through the input key (N5k, N6).

**Correction (2026-12-11, from an external source audit):** the arm registered as N5k also enables input-gated plasticity (`dyn=True`), so it is N4 + input key, not the input key alone. The claim that the input key alone caused the gains is withdrawn until the true key-only arm N1k (`key="input"`, no `dyn`) is measured (running). N4 alone (dyn without the key) stays at chance on S3 and MQAR, so dyn by itself does not produce them; whether the key needs dyn is open.

**Key-only arm N1k [DEV, seeds 100–102] settles the attribution.** The input key alone gives S3 1.00 at length 1,024 on all three seeds, MQAR kv 8 token accuracy 0.97–0.98 (sequences 0.82–0.87; N5k 0.999 / 0.99), and on the joint task selection 1.00, reselection 0.97–1.00 / 0.00–0.01 and held-out composition 0.81–0.95 (transplant 0.81–0.94; N5k 0.96–1.00). Input-gated plasticity alone (N4) does nothing on S3 or MQAR. So **the input key causes the state tracking and most of the recall and composition gain; input-gated plasticity adds recall precision and about 0.08 held-out composition on top of the key.** N5k (both) stays the reference. Harder MQAR (32 pairs, length 256, vocabulary 1,024, seed 100): Transformer 1.00, 2-layer Gated DeltaNet 0.002 (fails at this budget); N5k 0.90 token accuracy (whole sequences 0.02), N1k 0.11. So at 32 pairs the Transformer leads, N5k is second and well ahead of Gated DeltaNet and the key-only arm; input-gated plasticity matters most for capacity. Nagare does not win this setting yet.

**D6. Per-row capacity of the input-keyed store [DERIVED; predictions stated before the runs].** With the input key, row $i$ of the fast store reads $f_i=\sum_{j\in\mathcal N(i)}S_{ij}d_{t,j}$ and is written by a normalized delta rule on the key $\kappa=d_{t-1,\mathcal N(i)}\in\mathbb R^k$. For $P$ stored transitions with keys $K_i\in\mathbb R^{P\times k}$ and targets $v_i\in\mathbb R^P$, the NLMS fixed point is the least-squares solution of $K_is_i=v_i$; exact recall of all $P$ needs $\operatorname{rank}K_i\ge P$, so for generic keys **each row stores at most $k$ transitions exactly**, and with random keys the unexplained fraction per row is about $1-k/P$ (0.75 at $k=8$, $P=32$). Two consequences. (a) **Load:** in MQAR every transition is written, including the useless value→next-key and query-section transitions, so the row load is about $2P$, not $P$; an input-gated write rate can switch writes off on those steps and halve the load, which would explain why input-gated plasticity barely matters at 8 pairs (load ≤ $k$ either way) and matters a great deal at 32. (b) **Degree:** at fixed $N$, raising $k$ raises the exact per-row capacity. **Predictions (seed 100, MQAR 32 pairs, length 256, vocabulary 1,024):** (P1) at fixed $N=128$, accuracy rises with degree $k=8\to16\to32$; (P2) at equal fast-synapse count $Nk=1024$, $(N,k)=(256,4)\to(128,8)\to(64,16)\to(32,30)$ rises with $k$ if per-row rank is the limit (confound: the embedding width is $N$, so small $N$ also shrinks the key space); (P3) the write-rate gate carries the gain: N5ke (input-gated $\eta$ only) ≈ N5k, N5kl (input-gated $\lambda$ only) ≈ N1k; (P4) in trained N5k the write gate $\eta_t$ is lower on value→key transitions than on key→value transitions.

*Interim result (P2, equal synapse count, MQAR 32 pairs, seed 100, [DEV]):* $32\times30$ (960 synapses) 0.880 / 0.014; $64\times16$ (1,024) 0.911 / 0.027; $128\times8$ (1,024) 0.898 / 0.023 (token / sequence). Recall is flat across a 4× change in width at fixed $Nk$, as D6 predicts. $256\times4$ (1,024, pending) is the low-degree end of the same equal-$Nk$ control: a sharp drop there would show a minimum useful local degree. The per-row bound alone does not prove that total synapse count sets global capacity; the organizing hypothesis (external review) is $C_{\rm eff}=Nk\,\rho$, with a utilization factor $\rho$ set by local rank and conditioning, address sparsity, target compatibility, plasticity efficiency and retention. N7 targets $\rho$ through addressing, N8 through the write rule. Sequence accuracy stays near zero at all three shapes: the medium keeps most associations, not all of them.

**D7. Sparse keys turn the per-row limit into a population capacity [DERIVED from D6 and `brain/`; predictions stated before the runs].** The brain's answer to storing many items in fixed synaptic state is to recode the input sparsely before storage: dentate gyrus ~2% active before CA3 (`brain/01-neuroscience/09-hippocampus-and-memory.md`), mushroom body ~5% active after a ~40× expansion (`brain/comparative-cognition/laws.md`; FlyHash, Dasgupta et al. 2017). In Nagare: let the key be $\kappa_t=\mathrm{top}_a(d_t)$, the $a$ largest-magnitude coordinates of the drive, others zero, with the value (the delta target $d_t$) kept dense. Row $i$ is read and written only for tokens with an active unit in its neighbourhood, probability about $ak/N$, so its load is $L\approx P\,ak/N$ instead of $P$ (or $2P$ with useless transitions), and the per-row condition $L\le k$ of D6 becomes, in expectation, $P\le N/a$. **Correction (external review, 2026-12-11; checked):** this is a heuristic, not a guarantee. For uniformly random supports the exact engagement probability is $p=1-\binom{N-k}{a}/\binom{N}{a}$ ($ak/N$ is its first-order approximation); at $N=128$, $k=8$, $P=32$: $a=2,4,8$ give $p=0.12, 0.23, 0.41$, expected writes per row $3.9, 7.4, 13.2$ (against $k=8$), but only $Np=16, 29, 53$ rows see each association. The load is a mean with Poisson-like spread, so some rows overflow at any $a$; and the value must be read back from the $Np$ engaged rows alone. Capacity therefore has an **interior optimum** $a^*=\arg\max_a Q(a,N,k,P)$ rather than rising as $a$ falls. The learned embedding can also choose non-uniform supports, so measured behaviour may beat the uniform estimate. At $N=128$: $a=8\Rightarrow P\le16$, $a=4\Rightarrow32$, $a=2\Rightarrow64$. The cost: each association is spread over only about $ak$ rows, so too sparse a key leaves the readout too few coordinates of the value (a lower bound on $a$ set by the vocabulary). Fixed persistent state, no growing cache. **Arms:** N7 = N5k with $a=4$; N7a2, N7a8. **Predictions (MQAR 32 pairs, length 256, vocabulary 1,024, seed 100):** (S1) N7 ($a=4$, at its predicted limit) beats N5k's 0.90; (S2) $a=8$ is worse than $a=4$ (over the limit); (S3) $a=2$ is at least as good as $a=4$ on token accuracy unless the readout bound binds; (S4) at 8 pairs N7 stays at 1.00; (S5) the joint task (selection, release, composition) is not hurt. (S6, added with the correction) recall is non-monotone in $a$ over $\{2,4,8\}$ or flat between 2 and 4 (the readout bound).

**D8. Interference-aware writes (RLS) are the complement of sparse keys [classical; proposal A of `nagare-research-directions.md`].** NLMS with non-orthogonal keys loses earlier associations below the rank bound; recursive least squares on each row's local key, $P_i=(\sum a a^\top+\delta I)^{-1}$, $g=P_ia/(1+a^\top P_ia)$, $s_i\mathrel{+}=g\,e_i$, $P_i\mathrel{-}=g\,a^\top P_i$, stores up to $k$ transitions per row exactly (unit test). It cannot beat the rank bound, so the two mechanisms act on different terms: sparse keys lower the load per row, RLS removes interference below it. **Factorial** (MQAR 32 pairs): N5k (dense, NLMS), N7 (sparse, NLMS), N8 (dense, RLS), N8s (sparse $a=4$, RLS). Predictions: (R1) N8 > N5k but still short of 1.00 sequence accuracy (load $\approx 2P\gg k$); (R2) N8s is the best of the four; (R3) an interaction: RLS gains more with sparse keys. Cost: $Nk^2$ extra state reals (8,192 at $N=128$, $k=8$), so any win must also beat N5k given the same extra memory as ordinary synapses (e.g. N5k:512:d16, 9,216 reals); a diagonal $P_i$ is the cheap variant if full RLS wins.

**Factorial result [DEV; joint task seeds 100–102, benchmarks seed 100 only; replication running].** The **input key is the cause**; the random graph alone does nothing and input-gated plasticity alone is small.

| Arm (N = 128) | S3 T64 / T256 | MQAR kv 8 | Joint task: selection P2 / P4, reselection correct / stale, held-out composition |
|---|---|---|---|
| N1s (reference) | 0.18 / 0.17 | 0.10 | 1.00 / 0.99–1.00, 0.98 / 0.00–0.01, **0.58–0.81** |
| N4 (input-gated η, λ) | 0.19 / 0.17 | 0.15 | 1.00 / 1.00, 1.00 / 0.00, 0.40–0.70 |
| N5r (random graph), d 8 / d 16 | 0.19 / 0.17 | – | – |
| N1k (input key only) | 1.00 / 1.00, T1024 1.00 (3 seeds) | 0.97–0.98 (3 seeds) | 1.00 / 1.00, 0.97–1.00 / 0.00–0.01, 0.81–0.95 |
| **N5k** (input key + input-gated plasticity, i.e. N4 + key) | **1.00 / 1.00, T1024 1.00 (3 seeds)** | **1.00 (3 seeds)** | **1.00 / 1.00, 1.00 / 0.00, 0.96–1.00** (transplant 0.97–1.00) |
| **N5** (N4 + N5r + N5k) | **1.00 / 1.00, T1024 1.00 (3 seeds)** | **1.00 (3 seeds; kv 16: 1.00)** | **1.00 / 1.00, 1.00 / 0.00, 0.95–1.00** (transplant 0.95–0.99) |
| N6 (N5 + bilinear + read gate) | 1.00 / 1.00 (T512 1.00) | 1.00 | 0.97–1.00 / 0.97–1.00, 0.96–1.00 / 0.00, 0.83–0.90 |
| N6s (N1s + bilinear + read gate, no input key) | **1.00 / 1.00 (T512 1.00)** | – | – |
| GRU 64 / LSTM 64 | 1.00 / 1.00 (T1024 1.00) | 0.08 | – |
| Gated DeltaNet 2 layers | 0.23 / 0.18 | 1.00 | (1 layer, matched state: 1.00/1.00, 1.00/0.00, 0.23–0.47) |
| Transformer 2 layers | 0.23 / 0.18 | 1.00 | – |

On this development evidence N5 is the only model that is at the top on all three: state tracking with GRU/LSTM, recall with Transformer and Gated DeltaNet, and held-out composition well above every baseline. **Teacher removal:** N1s trained with no gate supervision (`noteach`) also reaches selection 1.00 and reselection 0.96–1.00 / 0.00–0.01 at N = 128, with held-out composition 0.33–0.84, so at this capacity the teacher is not what makes selection and release work. **Reading:** keying the fast store by the token turns each fast synapse row into a delta-rule associative memory of token transitions (store at $d_{t-1}\to d_t$, query at $d_t$), which is the property MQAR and the group table both need; the recurrent activity, now-key and recommit still carry the held item and the composition. **D5 graded:** the bilinear transition alone (N6s, no input key) solves S3 exactly to length 512, as predicted; the prediction that GRU/LSTM degrade at longer length is **refuted** (1.00 at 1,024); on A5 (60 elements) N6 and N6s are at chance at this budget, so the A5 prediction **failed** pending baselines under the same curriculum. N6 trades some composition (0.83–0.90) against N5 (0.95–1.00), so N5 stays ahead of N6. **Replication [DEV]:** N5 S3 is 1.00 at length 1,024 on seeds 100–102 and MQAR 1.00 on all three (kv 16: 1.00). **A5 is at chance for every model** (N5, N6, GRU, LSTM, Gated DeltaNet) at this budget, so it does not separate models. **N5k matches N5 on the joint task** (held-out composition 0.96–1.00), so the random graph is not needed; N5k replicates on the benchmarks (S3 1.00 at length 1,024 and MQAR 1.00 on seeds 100–102) and is the **new reference arm** (N1s + input key + input-gated plasticity). **Where the reusable intermediate lives (N5k, transplant by carrier, held-out operator pairs, seeds 100 / 101 / 102):** full state donor-following 0.998 / 0.991 / 0.974; activity $z$ only 0.002 / 0.009 / 0.000 (the recipient keeps its own answer, 0.99–1.00); now-slot only 0.537 / 0.963 / 0.917. Resetting $z$ leaves accuracy at 0.93–0.98, resetting the full state drops it to 0.12–0.13. So the intermediate is carried by the fast synapses, not by the activity, and the slot alone is sufficient on two of three seeds. Transplant moves the whole synaptic state, so which associations carry it is not yet localized. **Without the teacher**, N5 keeps selection and release (1.00, 0.00 stale) but held-out composition falls to 0.41–0.68 (Gated DeltaNet, also untaught: 0.23–0.47): the teacher still helps composition, and a fair comparison must give the baselines equivalent intermediate supervision or compare untaught to untaught. Not yet shown: replication seeds on the benchmarks, N5 without the teacher, longer lengths, A5, and the DeltaNet + recommit control.

Three kinds of state, one medium (RDM-01, §4.1–§4.6). Nothing is assigned a cognitive role.

| State | What it is | Timescale |
|---|---|---|
| $z$ | activity of $N$ small units | fast |
| $S$ | fast synaptic state, **sparse and local**: $S_{ij}$ exists only on edges of a local graph $A$ | slow within an episode |
| $m$ | local modulatory signals, one per unit | in between |

Persistent weights $W$ (same sparsity) and structure are the same loop one level slower.

**Full state and time indices.** $X_t=(z_t,S_t,m_{t-1},\bar a_{t-1})$. Step $t$ reads the modulators and activity average computed at the end of step $t-1$, and produces $(z_{t+1},S_{t+1},m_t,\bar a_t)$. Any arm that adds a dynamic variable (a latch rate, an uncertainty $p_i$) adds it to $X$.

**Execution order within one step:**
1. $z_{t+1}=\Phi(z_t,u_t;W+S_t,m_{t-1})$, the fast step using the previous modulators;
2. $\varepsilon_t$ from $S_t$, before any write;
3. $\bar a_t$ updated from $z_{t+1}$, then $m_t=\mu(\cdot)$;
4. $S_{t+1}$ written with gain $\eta(m_t)$, normalized, after retention λ.

The error uses the *old* $S_t$ and the write produces $S_{t+1}$, so the order is causal.

### 4.1 Activity reads slow state as its conditions

$$z_{i,t+1}=\phi\Big(z_{i,t},\;\textstyle\sum_{j\in\mathcal N(i)}(W+S_t)_{ij}\,z_{j,t},\;u_{i,t},\;m_{i,t-1}\Big)\qquad\text{[provisional]}$$

The effective connectivity is $W+S_t$: what was written this episode changes how activity flows. $\phi$ is one shared nonlinearity, the second ingredient. **$\Phi$ is local by construction**: no layer normalization, softmax or global gain anywhere inside it, because any global operation would leak non-local information into surprise (§4.2).

**RDM-01 form.** Scalar units on a ring graph of degree 8:

$$z_{i,t+1}=\tanh\big(a_i z_{i,t}+g_i(m)\textstyle\sum_{j\in\mathcal N(i)}(W+S_t)_{ij}z_{j,t}+d_{i,t}+b_i\big),$$

with drive $d_t=E[x_t]$ and homeostatic gain $g_i=\exp(w_g(\bar a_i-a^\star))$.

**Multi-step notation.** $\Phi^T(z_0,u_{1:T};W+S,m)$ is $T$ applications with a **fixed** number of steps (not run to convergence); $u_t=0$ is an input-free step. $S$ and $m$ evolve during the $T$ steps unless a test states they are held fixed.

**Definition: induced operation.** Slow state $(S,m)$ *induces* an operation $f$ when, with a fixed linear decoder $D$ shared across contexts,

$$\Pr_{u\sim\mathcal U}\Big[\,D\big(\Phi^T(z_0,u;W+S,m)\big)=f(u)\Big]\ge1-\varepsilon$$

for a **family** of inputs $\mathcal U$ that includes inputs never seen with that $(S,m)$ in training. Different slow states must induce different functions, and the map from slow state to function must be learnable.

**Composition.** If $(S_a,m_a)$ induces $f_a$ and $(S_b,m_b)$ induces $f_b$, running them back to back induces $f_b\circ f_a$ on held-out pairs. The second window starts from whatever the first left, which is the operational definition of composition; a diagnostic variant holds $S$ and $m$ fixed within each window. The second operation can be induced at three levels, reported separately:

| Level | What induces $\mathcal O_b$ after $\mathcal O_a$ | What it shows |
|---|---|---|
| I1 cue | an input token that induced $b$ in training | operations are addressable and survive carry-over |
| I2 transfer | the $(S_b,m_b)$ configuration identified for $b$ is written in | the identified configuration *is* the operation |
| I3 internal | nothing: the task's history calls for $b$ | the medium sequences its own operations |

The earlier operator tasks are I1. I3 is where logic becomes decision.

### 4.2 The write law

$$C_t=(W+S_t)\circ A,\qquad \varepsilon_{t}=d_t-C_t z_t,\qquad S_{ij,t+1}=\lambda_i S_{ij,t}+A_{ij}\,\frac{\eta_{i}(m_t)\,\varepsilon_{i,t}\,z_{j,t}}{\epsilon_0+\lVert z_{\mathcal N(i),t}\rVert^2}\qquad\text{[provisional]}$$

with $\epsilon_0=1$ in RDM-01.

**What the error is.** $C_tz_t$ is the synapses' prediction of the drive the input will deliver; $\varepsilon$ is the input the medium's own connectivity did not predict. Predicted input writes nothing; repeated input is written until it is predicted, then writing stops. The earlier form $\varepsilon=z_{t+1}-\Phi(z_t,0)$ measures how much input *moves* activity. In a linear medium it equals $Bu_t$, nonzero for perfectly predictable input [DERIVED]. It is kept as a declared arm (A3s_perturb).

**Six quantities kept apart:**

| Quantity | Meaning | In RDM-01 |
|---|---|---|
| activity | how much is changing | $\lVert z_{t+1}-z_t\rVert$ |
| prediction error | how far input departs from the synapses' prediction | $\varepsilon$ |
| reducible uncertainty | how much a synapse's estimate could still improve | $p_i$ (§4.3) |
| irreducible noise | error no write can remove | $R_i$ (§4.3) |
| relevance | how much a stored item will be needed | not computed yet: the missing input for holding writes (§4.3–§4.4) |
| urgency | how much is gained by writing *now* | not computed; high when the source of the content is about to disappear |

**Write stability [DERIVED, isolated update].** For one unit, a write with step $\eta$ scales its error on the same input by $1-\eta\lVert z_{\mathcal N(i)}\rVert^2$. The raw delta rule is stable only for $\eta<2/\lVert z_{\mathcal N(i)}\rVert^2$, which a dense or high-activity medium violates (RDM-01's first dense arm diverged). The normalized write contracts the error for any $0<\eta<2(1+\epsilon_0/\lVert z_{\mathcal N(i)}\rVert^2)$, using only the unit's own neighborhood. This holds for one isolated update; recurrent stability is measured, not derived.

**Retention is separate from writing.** With the gate shut, $S_{t+1}=\lambda S_t$, so a trace decays as $\lambda^t$: λ = 0.99 keeps 30% after 120 steps [DERIVED]. Closing the gate protects content from overwriting; only λ near 1 keeps it. RDM-01 learns λ per unit, initialized at 0.999.

**Locality.** The update of $S_{ij}$ needs the postsynaptic error $\varepsilon_i$, the presynaptic activity $z_j$ and the postsynaptic modulator $m_i$. That is a **three-factor rule with the error as one factor**: local given that each unit makes its own error available to its incoming synapses, as in predictive-coding and dendritic error models [MODEL]. Locality also needs $W$ and $S$ to be sparse and local: a dense $W$ makes surprise global.

**This is a gated delta rule on a fast-weight matrix, a known mechanism** (fast-weight programmers, DeltaNet). The theory does not claim the rule is new. It claims the rule, running in a nonlinear medium, is **the whole loop**. Gated DeltaNet matches RDM-01 on binding [DEV], as it should.

### 4.3 The gain: two purposes, one law

The modulator sets the write gain $\eta_i(m)$. Development showed that one gain must serve two purposes:
- **Learning writes** record what was not predicted.
- **Holding writes** keep a stored item usable while it is needed (§4.4).

Their right signals differ.

**Learning writes: the optimal gain [DERIVED].** Treat unit $i$'s incoming synapses $s_i$ as an estimate of a map from activity to drive, $d_{i,t}=s_i^\top z_{\mathcal N(i),t}+v_t$, with noise $v_t\sim\mathcal N(0,R_i)$ and isotropic uncertainty $P_i=p_iI$. The minimum-variance (Kalman / recursive least squares) update is

$$s_i\leftarrow s_i+\frac{z_{\mathcal N(i)}}{\lVert z_{\mathcal N(i)}\rVert^2+R_i/p_i}\,\varepsilon_{i,t},\qquad p_i^{+}=p_i-\frac{p_i^2\lVert z_{\mathcal N(i)}\rVert^2}{d_i\,(p_i\lVert z_{\mathcal N(i)}\rVert^2+R_i)},\qquad p_i\leftarrow p_i^{+}/\lambda_i+Q_i,$$

where $d_i=\lvert\mathcal N(i)\rvert$. The scalar uncertainty line is the trace-preserving isotropic projection of the exact covariance update. Three consequences:
1. **The normalized write of §4.2 is this update with $R_i/p_i=1$.** A learned gate should set the noise-to-uncertainty ratio $\rho_i=R_i/p_i$, rather than scale raw surprise.
2. **Retention, process noise and measurement noise are distinct.** They coincide only in the forgetting-factor special case ($Q_i=0$), where dividing $p$ by λ makes λ act as process noise.
3. **Surprise is evidence about both uncertainty and noise**, since $\mathbb E[\varepsilon_i^2]=p_i\lVert z\rVert^2+R_i$. High surprise at low uncertainty is attributed to noise, and the optimal gate *closes*, a split a pure surprise gate cannot make. Environmental change produces the same signature; a change detector (sustained high $\varepsilon^2$ at low $p_i$ raising $Q_i$) is the corresponding arm.

These assumptions (linear map, Gaussian noise, isotropy) hold only approximately in a tanh medium, so the form is a principled default to test (arm A3k).

**Holding writes need relevance, not surprise [DERIVED; DEV].** An item that is held has, by construction, just been retrieved through the synapses, so it is *predicted*. The steps after a successful retrieval are low-surprise steps, and a gain driven by $\varepsilon^2$ shuts on exactly the writes that keep the item (§4.4). A general bound says the same (`../archive/2026-12-11-pre-core-nagare/Held-Present-Discrete-Design.md`, P2): when the needed item is independent of the past, a gate that reads only surprise fires with the same law at the needed step as at each of $D$ distractor steps. It therefore keeps the item with probability at most $1/V+1/(D+1)$ in a single overwritable slot. Escaping the bound means representing *why* the item is needed, which is relevance. Development supports this:

| Measure (3 seeds) | A2 | A3s |
|---|---|---|
| cost of freezing writes after retrieval | 0.35 | none, at any $D$ |
| write magnitude just after retrieval | 2.31 | 0.72 (about a third) |

A3s's 0.50 sits above the single-slot bound because its superposed store keeps both pairs; it is exactly the no-pointer level $1/P$ (§4.4).

**The modulator split.** One law ($\varepsilon z^\top$, one normalizer) with a modulator that reads different signals for different purposes:
- surprise or reducible uncertainty sets learning writes;
- relevance sets holding writes;
- unexpected uncertainty (sustained change) sets release.

This matches Doya's reading of neuromodulators as learning-system parameters [MODEL]. The open problem is where relevance comes from without oracle labels (§11, Q2). In the distractor task the right signal is "a query has just been answered". A first local proxy failed [DEV]: the share of each unit's drive coming from $S$ rises steadily through the distractors instead of peaking at retrieval. Two local candidates follow, in order of cost:
- **A3d: let the modulator read its own drive $d_i$.** RDM-01's $\mu$ sees only $\varepsilon^2$ and $\bar a$, so it *cannot* open on a query token even if the outer loop wanted it to. The QUERY token reaches every unit through its embedding. A $\mu$ that reads $d_i$ can learn "open for $k$ steps after this input" with no oracle label. This is relevance learned by the outer loop, the same way every other parameter is.
- **A3e: an eligibility trace.** Each synapse keeps a decaying trace $e_{ij}\leftarrow\gamma e_{ij}+\varepsilon_iz_j$, and a third factor applies it: $\Delta S_{ij}\propto r_t\,e_{ij}$. This is TD(λ) applied to fast weights. It needs a third factor $r_t$ that exists *within* an episode; the loss does not. The honest candidates are a local match signal at retrieval, or the drive of a query-like input, so A3e reduces to A3d plus memory of when the signal fired.

Phase–amplitude coupling between a "query band" and a "stored band" was proposed as a physical relevance signal. It measures co-activity, the same quantity as the failed proxy, and co-activity is not future use. It is not adopted.

**Predictable but needed.** Pure surprise gating starves writes for content that is predictable yet must be recorded or accumulated. Two safeguards are declared, each with an ablation: a learned baseline write rate $\eta_0\ge0$, and tasks in which predictable items must be stored:

| Task | Definition | Floor | Threshold [PRED] |
|---|---|---|---|
| **familiar re-binding** | binding(4) where two pairs also appeared in each of the previous 3 episodes, queried on a familiar key after 16 distractors | 1/8 | ≥ 0.90, and within 0.05 of novel keys |
| **count** | a target token, then 20 tokens in which it recurs 1–7 times, QUERY; answer the count | 1/7 | ≥ 0.90 |

Both run with $\eta_0$ learned and with $\eta_0=0$. If they pass only with $\eta_0>0$ and $\eta_0$ is large everywhere, the gate is regulation, not selection.

### 4.4 Selection: the bottleneck

**Four capabilities, measured separately.** Earlier revisions used "holding" for four things that fail independently:

| Capability | Question | Instrument | A2 [DEV] |
|---|---|---|---|
| storage | is each pair in $S$? | wrong answers that are some stored value vs outside the store | out of store ≈ 0.00 at every P (2–8) and D (0–64) |
| addressing | does a key retrieve its value? | requery: present the key again at use | 1.00 |
| selection | with no key at use, is the *queried* pair the one used? | correct / (correct + stored-other) | 0.59 / 0.39 / 0.30 / 0.18 / 0.13 at P = 2 / 3 / 4 / 6 / 8, D = 16 |
| utilization | is the operator applied to what was selected? | value-changed swap: donor-following 0.01 | intact |

Storage, addressing and utilization work. **Selection fails.** Every error A2 makes on mixed-P distraction is a stored value of the wrong pair. None is a value outside the store. The Stage 02 question is therefore how the medium tracks *which stored item is current*, not how it keeps an item alive.

**What carries the selection signal [DEV, causal, 3 seeds].** Write $S_{\text{op}}=\Lambda^kS_{\text{ret}}+I$, where $I$ is everything written after retrieval (intact minus writes-off-after-retrieval). Swapping $I$ between episodes transfers *which pair* is answered (donor-following 0.60–0.64 when the donor queried the other key) and never the value (0.01 when only the value differs). Swapping $z$ transfers nothing. The signal is a pointer written into the synapses, not a copy. Sprint 3b adds four properties:
- **latent:** accuracy at the operator is flat from 0 to 40 input-free steps (to 120 in `holdmix`). Zeroing $z$ costs nothing. Restoring $S$ to its pre-retrieval value removes the effect. Ridge probes read the queried pair from $S$ at 0.50–0.65 and from $z$ at chance.
- **distributed:** removing $I$ inside any rank-$P$ subspace (key-state, value-state, operator-state or distractor-state span) costs no more than a matched random subspace. There is no small pointer subspace.
- **content interferes, time does not:** at D = 64, input-free filler gives 0.60 and distractor filler 0.54; at D = 16 they are equal (0.58 vs 0.60).
- **weak, and it does not scale:** the swap shifts answers toward the donor by about 0.12 at P = 2, 0.04–0.08 at P = 3–4, and not at all at P = 6–8.

**The tag-margin model is falsified, in the "collapses faster" direction.** The model treats the readout as a competition among $P$ noisy associations, one boosted by $\delta$: $\Pr=\int\phi(x-\delta)\Phi(x)^{P-1}dx$. Calibrated on mixed-P A2 at P = 2 (0.59, $\delta\approx0.32$), it predicts 0.59 / 0.43 / 0.34 / 0.24 / 0.19. Observed: 0.59 / 0.39 / 0.30 / 0.18 / 0.13, within 0.05 of chance from P = 3. Mixed-P training also lowered P = 2 from about 0.70 to 0.59. The pointer separates the queried pair from roughly one competitor and carries little beyond that. The footprint decomposition fits: both pairs' footprints are slightly weakened, the competitor by 0.00–0.10 more, and most of $I$ lies outside both. It is a weak, diffuse bias (closer to competitor suppression, Anderson, Bjork & Bjork 1994, than to strengthening), not a targeted mark.

**Relevance-timed writes are not the lever [DEV, distract(16), 3 seeds].** §4.3 argued that holding writes need relevance, and A2T added a write gated by an oracle "query just answered" signal. The controls decide it:

| Arm | Extra write in the relevance window | distract(16) | selection P = 2 / 3 / 4 |
|---|---|---|---|
| A2T | $z_tz_t^\top$, oracle timing | 0.77 (0.69–0.85) | 0.78 / 0.43 / 0.29 |
| A2Tshift | same write, random timing | 0.77 (2 seeds) | 0.78 / 0.42 / 0.29 |
| A2Trand | random matrix, norm-matched | 0.70 (0.51–0.82) | 0.72 / 0.40 / 0.29 |
| A2Tanti | $-z_tz_t^\top$ | 0.71 (0.62–0.76) | 0.70 / 0.42 / 0.30 |
| A2Tdir | $z_{t+1}z_t^\top$ (directed) | 0.63 (0.56–0.73) | 0.62 / 0.38 / 0.27 |
| A3sF | surprise gate floored in the window | 0.61 (0.50–0.76) | 0.62 / 0.38 / 0.27 |
| A3d | modulator reads its own drive | 0.50 (0.49–0.52) | 0.50 / 0.34 / 0.26 |

Query-timed and random-timed writes score the same (0.77 vs 0.77), so whatever A2T adds is not relevance. No arm beats A2 (0.69–0.81) by more than seed noise, and none lifts P ≥ 3 off chance. The directed tag is worse than the symmetric one. Flooring the surprise gate partly restores A3s (0.61 vs 0.50, carried by one seed). A3d learns nothing from its drive in 1,500 steps.

**Reselection fails completely [DEV].** `reselectmix`: query $k_a$, filler, query $k_b\ne k_a$, filler, operator; answer from $k_b$. A2 and A3s both land at chance between current and stale (P = 2: 0.49 vs 0.51). Checkpoints trained without reselection answer the *stale* pair 0.68 of the time zero-shot: the first pointer perseverates. The medium has no release operation, and end-to-end gradient does not produce one in 1,500 steps (§11, Q8).

**Composition over held-out operator pairs fails [DEV].** `bindperm` applies two of several permutations in sequence. In distribution 0.67–0.69, held-out pairs 0.32–0.33, for A2 and A3s alike.

**Hold by re-storing: a slot-free design from the same law.** If selection means "which stored association is current", the medium's own write rule suggests the remedy: store the current item again, under a key that means "now". With a learned constant pattern $c$, write during the relevance window

$$\Delta S=\eta_N\,g_t\,\frac{\big(z_{t+1}-(W+S)c\big)\,c^\top}{1+\lVert c\rVert^2}\circ A,$$

and read it back on every step through the same synapses: drive $+\!=\beta\,(W+S)c$. For an isolated write [DERIVED, linear]:
- **independent of P:** the delta error drives $(W+S)c\to z_{t+1}$ by the factor $1-\eta_Ng\lVert c\rVert^2/(1+\lVert c\rVert^2)$ per step, whatever else is stored;
- **release is free, for an isolated write:** a later write under $c$ replaces the earlier one (a delta rule replaces; a Hebbian rule would superpose). The trained loop resists this (results below);
- **composition:** writing each intermediate result under $c$ makes the newest result current, which is what chain(k) needs;
- **no new carrier:** the same synapses and law, one learned vector and two scalars.

Its cost is crosstalk. Writes under $c$ land on the same entries that store the pairs, and they disturb them in proportion to $c$'s overlap with stored keys (about $1/\sqrt N$ for random $c$).

Results [DEV, 3 seeds; selection at P = 2 / 3 / 4 / 6 / 8, D = 16]:

| Arm | Write | Read | distractPmix selection | reselect P = 2 (correct / stale) | bindperm held-out |
|---|---|---|---|---|---|
| A2 | none | none | 0.59 / 0.39 / 0.30 / 0.18 / 0.13 | 0.49 / 0.51 | 0.32–0.33 |
| A2N | oracle window | **none** | 0.69 / 0.49 / 0.36 / 0.22 / 0.15 | 0.50 / 0.50 | 0.37 |
| A2Nshift | random window | none | 0.53 / 0.34 / 0.24 / 0.17 / 0.13 | — | 0.32 |
| A2Nl | learned gate | none | 0.61 / 0.40 / 0.31 / 0.19 / 0.13 | 0.51 / 0.50 | 0.37 |
| **A2Nr** | oracle window | $\beta(W+S)c$ | **0.86 / 0.67 / 0.51 / 0.31 / 0.22** | 0.48 / 0.52 | 0.35 |
| A2Nrshift | random window | yes | 0.57 / 0.38 / 0.29 / 0.18 / 0.12 | 0.50 / 0.50 | 0.31 (1 seed) |
| A2Nrl | learned gate | yes | 0.56 / 0.36 / 0.27 / 0.16 / 0.12 | 0.51 / 0.49 | 0.35 |

The first implementation wrote under $c$ but never read it, so A2N tested a write-side perturbation, not the design. That perturbation helps, and only when it is timed to the query (0.69 vs 0.53 at P = 2), but it stays P-dependent and does not reselect. With the read path, the now-key beats A2 at every P on every seed (+0.27 / +0.28 / +0.21 / +0.13 / +0.09; P = 2 per seed 0.85, 0.86, 0.88). It also carries a strong pointer: swapping $I$ moves 0.75 of answers to the donor, against about 0.12 for mixed-P A2. Three things limit it:
- **It is still P-dependent.** The isolated-write derivation does not survive crosstalk and retrieval noise in the trained medium. P = 6 and 8 are outside training.
- **It worked only with oracle timing at 1,500 steps.** Random timing (0.57) or a learned gate (0.56) gave A2's numbers. *Superseded below:* with oracle fading and a reselection phase the learned gate reaches 0.96 at P = 2 with no oracle at evaluation.
- **It does not release; it perseverates.** Zero-shot on reselection, the distract-trained A2Nr answers the stale pair 0.56–0.81 at P = 2 (A2: 0.52–0.61). Trained on reselection it stays at chance. Causal decomposition below.

**Release: causal decomposition [DEV, eval-time interventions on saved checkpoints, `archive/2026-12-11-nagare-pre-core/experiments/nowcausal.py`].** Reselection P = 2/3/4 pooled, distract-trained A2Nr, correct / stale, means of 3 seeds. All interventions act from the second QUERY.

| Intervention | correct / stale | Reading |
|---|---|---|
| none | 0.23 / 0.55 | perseveration |
| write off | 0.21 / 0.58 | the old item is **not** being re-stored; refutes "continual reinforcement" |
| write target without this step's read | 0.25 / 0.52 | the direct read→target term is small; refutes the one-step form of the loop |
| read off | 0.29 / 0.35 | the read of the old slot drives stale answers |
| clear slot (read becomes $Wc$) | 0.32 / 0.36 | same |
| read gated off across the window; slot emptied as it opens | 0.31 / 0.31 | own content, oracle timing |
| **transplant the new item's slot** | **0.49 / 0.29** | the readout can use the new item |
| transplant the old item's slot | 0.16 / 0.64 | the slot decides the answer |

Direct measurement of the slot after the second write window, as least squares on the single-query slots ($h-Wc=a\,h_{\text{old}}+b\,h_{\text{new}}$): A2Nr keeps $a=0.81$–$0.84$ of the old item and writes only $b=0.30$–$0.34$ of the new one. A2N (no read) gives $a\approx0.35$, $b\approx0.6$–$0.7$. **Representation is not the failure; the transition is.**

Linearised, for one row of the slot $h=(W+S)c$ in a write window: $h\leftarrow h+\eta'(v-h)$ with target $v\approx r_{\text{new}}+\alpha h$, where $\alpha$ is the read's closed-loop gain *through the carried state* (not the one-step target, which the second row rules out). Then $h_{t+1}=\big(1-\eta'(1-\alpha)\big)h_t+\eta'r_{\text{new}}$ [DERIVED]. Holding through distractors needs the read to regenerate the state, $\alpha\to1$. Switching in a $k$-step window needs $\eta'(1-\alpha)k\gtrsim1$. One $\alpha$ cannot do both: switch time grows as $1/(1-\alpha)$. The read-strength sweep shows the trade-off on the trained model (P = 2): holding 0.39 / 0.68 / **0.85** / 0.51 at $\beta\times$ 0 / 0.5 / 1 / 2, while reselection stays at 0.24–0.34 throughout. A design defect compounds it: the now write is normalised by the global $1+\lVert c\rVert^2$, but each row sees only its 8 neighbours, so the per-step replacement fraction is $\eta'_i=\eta_N\lVert A_i\circ c\rVert^2/(1+\lVert c\rVert^2)\approx0.12$, and one 4-step window replaces at most $1-(0.88)^4\approx0.40$ of the slot.

**Gated sample-and-hold (A2G).** One content-free gate $g_t$ opens the write and closes the read: drive $+\!=\beta(1-g_t)(W+S)c$, and $\Delta S_i=g_t\,\rho\,\big(z_{t+1}-(W+S)c\big)_i\,(A_i\circ c)/\lVert A_i\circ c\rVert^2$, with per-row normalisation, so $\rho$ is the exact fraction replaced (unit-tested). In slot terms $h\leftarrow(1-\rho g)h+\rho g\,v$: a GRU update gate realised in synapses. Results [DEV, 3 seeds]:
- **The slot now switches.** Trained on reselection, the slot after the second window is $b=0.58$–$0.84$ new, $a=0.18$–$0.42$ old (A2Nr: 0.30–0.34 / 0.81–0.84).
- **But the answer does not follow.** Reselection stays at chance (0.53/0.47, 0.49/0.51, 0.49/0.51), every answer is one of the two queried items, and transplanting the new slot changes nothing ($\mathcal P\approx0$). Training on reselection produces a readout that ignores the slot; distract-trained checkpoints use it (transplant-new 0.49–0.76). The failure has moved from release to **use**: a credit-assignment trap, not a missing mechanism.
- On distractPmix A2G is unstable across seeds (0.91, 0.57, 0.58 at P = 2). Its random-timing control A2Gshift is at chance on reselection (0.48 × 3). On `bindperm`, A2G and A2Gshift both fall to 0.28–0.36: the oracle window opens exactly on the two operator steps, so the gate shuts the read when the operators need it. That arm is invalid for composition, not a failure of the mechanism.
- **Curriculum partly escapes the trap** (`archive/2026-12-11-nagare-pre-core/experiments/curriculum.py`: the distract-trained checkpoint, which uses the slot, fine-tuned 750 steps on reselection). A2Nr reaches P = 2 correct / stale 0.48/0.52, 0.54/0.42, **0.66/0.32** (from scratch: chance). A2G gets 0.46/0.25, 0.38/0.30, 0.32/0.31, losing correct answers to other stored pairs. Neither is near the target (stale ≤ 0.10). Order of training matters, so part of the gap is credit assignment; the rest is open. A learned scalar gate (A2Gl) stays at A2's level everywhere (distractPmix 0.51–0.53, reselection chance).

**Learned timing without labels at evaluation: oracle fading + reselection [DEV, 3 seeds; historical, the current form is §4.0].** Train the learned gate with $\tilde g=(1-f)g^{\text{oracle}}+fg$, $f$ ramped 0 → 1 over 60% of 2,500 distraction steps, then fine-tune 2,000 steps on reselection with the learned gate only. The sample-and-hold form (core arm N1 = A2Gl) reaches selection 0.96 / 0.77 / 0.40 at P = 2 / 4 / 8, reselection 0.84 correct / 0.09 stale, and transplant presence 0.96, with no oracle at evaluation. Controls on the same schedule: A2 0.43–0.73 / 0.27–0.57; learned gate without fading 0.37–0.75 / 0.24–0.63. Fading is the main contributor to release; training length also contributes to selection. Limits at the time: D = 0 failed, release residue 0.05–0.13, held-out two-operator composition 0.43. *Superseded (§4.0):* abrupt teacher removal works as well as fading (the teacher matters, the ramp does not), mixed-delay training removes the D = 0 failure (D4), and symbol recommit lifts held-out composition (D3). The now-key is a designed mechanism with learned regulation; this is not yet H4.

**What activated storage is, after Sprint 3b.** At P = 2, A2 is Cowan's embedded process in a medium: the item stays in storage and a weak synaptic bias makes it current. That bias exists and is causal and latent. It is too weak to scale past two pairs, and it cannot be moved to a new item. The now-key makes the bias strong (pointer 0.75, +0.21–0.28 at trained P) with the same law, but only when told *when* to write, and it cannot yet let go. Selection now splits into two named problems: **relevance** (when to write) and **release** (how to replace).

**Why not slower units or a fixed buffer.**
- **Uniform slowness fails [DERIVED].** For $x_{t+1}=\lambda x_t+(1-\lambda)u_t$ with unit-variance distractors, holding a sign through $D$ steps at accuracy 0.9 needs $\lambda^D\ge1.28\sqrt{(1-\lambda)/(1+\lambda)}$. The fastest compatible update is $T\ge\ln4/\ln(1/\lambda)$: 17 / 48 / 147 / 472 steps for $D$ = 16 / 64 / 256 / 1024, roughly $D^{0.8}$. The `leak` arm confirmed it (a quarter of units slow: 0.54; all slow: binding 0.07). This corrects `brain/UNDERLYING-ANALYSIS.md` §3.1 (1,399 steps for D = 64). It rules out fixed linear holding, not plastic or nonlinear holding.
- **A surprise latch fails** (§4.3 class; 0.49–0.55).
- **A separate buffer is the comparison, not the default.** The HPT (§7) holds the current item in latched slots. It is the engineered answer to the failure measured here, and the yardstick for the now-key.

### 4.5 Clean-up and decisions need the nonlinearity

A delta rule alone converges to a least-squares map, which has no discrete attractors. Basins come from the nonlinear $\Phi$ acting on $W+S$ [MODEL: Hopfield-type networks]. Whether delta-written $S$ in a saturating $\Phi$ yields usable basins is **open**, and it carries the reduction's clean-up claim, so it is tested early.

**Basin test (gating; cheap).** After retrieval, run input-free steps and look for a near-fixed point $z^*$ that decodes the retrieved item. A basin needs both of the following:
- **local contraction:** the spectral radius of $\partial\Phi/\partial z$ at $z^*$, with $S$ frozen, is below 1 (magnitudes **< 1** mean perturbations die; > 1 means they grow);
- **empirical return:** perturbations of radius $r$ return to a state decoding the same item, for $r$ above the medium's own step-to-step noise.

Result [DEV, binding-trained A2, 3 seeds] (`probes.basin`): after retrieval, input-free steps settle (step change 0.011–0.015) with spectral radius 0.87–0.94 and 88–97% of directions contracting. Linear $\phi$ diverges (ρ 1.16–1.22). The settled state decodes the retrieved item at only 0.14–0.27 (chance 0.125). A content-neutral ping recovers 0.13–0.17. Presenting the key again recovers 1.00.

**Stability is not memory [DERIVED].** A map with Lipschitz constant $L<1$ shrinks the distance between any two states by $L$ per step, so after $k$ steps the difference between trajectories has shrunk by $L^k$. A single contracting attractor therefore erases whatever distinguished the trajectories that entered it. A2's $z$ contracts to nearly the same state whichever item was retrieved; the item survives only in $S$, where the key reaches it. An attractor that holds an item must contract *within* the item's class and keep classes apart: several attractors, not one. The criterion is content-relative (the multiscale framework's §11, adopted in §6): irrelevant perturbations must leave the decoded content unchanged, and relevant inputs must change it as the computation requires. A2 is stable and content-erasing.

The ping result places A2 on the "storage" side of the Wolff et al. (2017) distinction: a neutral impulse reveals hidden working-memory states in humans, but in A2 it reveals nothing, so the retained association is cue-addressable storage, not a latent active state. This answers Q4 for RDM-01 as trained: delta-written synapses in a tanh medium give one contracting attractor, not item basins.

**Commitment need not be a fixed point.** A decision is defined operationally: the decoded choice stays constant over a window $w$ and returns after a perturbation below a threshold radius. Fixed points, limit cycles and long metastable dwells all qualify.

### 4.6 Learning in two loops

- **Inside an episode:** only the local laws run. No gradient touches $S$ or $m$.
- **Across episodes:** gradients train the law's parameters ($\Phi$, $W$, $\mu$, λ, $\eta$, decoder) by full backpropagation through time through $z$, $S$, $m$ and $\bar a$. The medium learns *how to write itself*, not what to store.

| Component | Local? |
|---|---|
| recurrent activity, synaptic update, modulation, normalization | yes (neighbourhood only; the update given each unit's own error) |
| input encoding, output decoding | no: a learned embedding to every unit; one linear readout |
| outer-loop training | no: global backpropagation through time |

Only the inference-time dynamics are local. The theory claims no end-to-end biological locality.

**Who found it: the law or the outer loop?** A capability shaped by global backpropagation through time is attributable to the local law only if it survives when the outer loop is starved. The control is the **frozen-outer-loop arm (A2-frozen)**:
- train only the decoder, the encoder and the scalar gains (λ, $\eta$, $\eta_0$, $w_g$);
- leave $W$, $\phi$'s parameters and $\mu$ at their random initialization.

If binding and the tag (swap test, §4.4) survive, they are properties of the law. If they need trained $W$ and $\mu$, they are products of end-to-end optimization acting through the law. That still supports H1, but H4 must be argued from the ablations alone (§8.5).

**Result [DEV].** A2-frozen binds perfectly (binding(4) 1.000), so binding is a property of the local law with random $W$ and $\mu$. On distract(16) it scores ≈ 0.50 with no pointer under swap, so the selection signal needs outer-loop training of $W$ and $\mu$.

## 5. How the capabilities arise from the one loop

**Tasks:**
- **binding(P):** P key–value pairs, QUERY, a key; answer the value. **Pair-correct:** on swap-twin sequences (identical except two values exchanged), score 1 only if both twins are right; a key-blind model scores 0.
- **distract(D):** 2 pairs, QUERY, key, D distractors (blank or value, p = 0.5), an operator o; answer (value + o) mod 8.
- **recall(D):** a symbol, D blanks, QUERY; answer the symbol.
- **chain(k):** 2 pairs, QUERY, key, k operators; answer (value + Σo) mod 8.
- **tp_heldout:** a symbol, QUERY, two of four non-commuting permutations, tested only on held-out permutation pairs.
- **evidence(n, q):** two candidates, then n evidence tokens (the true one with probability q), QUERY. The ideal observer's log-odds are $(n_A-n_B)\log\frac{q}{1-q}$ [DERIVED].
- **connect(E, h):** E edges among 8 nodes, QUERY, two nodes; is there a path of at most h edges? h > 1 needs multi-hop inference.

**Threshold rule.** Thresholds come from what the mechanism predicts, not from the earlier best:
- exact holding predicts ≥ 0.95, and ≥ 0.90 at the longest condition;
- generalization to unseen combinations or lengths is set at 0.8;
- every threshold is at least the midpoint between the earlier best and 1.0.

A threshold means a mean over ≥ 10 fresh seeds at or above it, with ≥ 90% of seeds at or above it. **Labels are names for tests:** passing "decision" is evidence for that row's test, not for decision-making in general.

| Capability | Mechanism in the loop | Test and threshold [PRED] | Earlier best | RDM-01 [DEV] |
|---|---|---|---|---|
| memory | activity written into $S$ | binding(4) pair-correct ≥ 0.9; partial-cue reconstruction | 0.997 with supplied bind | **1.000** at P = 8 |
| context | $S$, $m$ reshape $\Phi$ | role conflict ≥ 0.95 | 0.997 with supplied gate | untested |
| holding, stored content | gain closes on familiar input; $S$ persists | distractors before query ≥ 0.95; recall 120 → 240 ≥ 0.95 | 0.00–0.76 | 0.991 (A3s); recall **1.000** |
| holding, retrieved content | selection of the current stored association (§4.4) | distract(16) ≥ 0.95, distract(64) ≥ 0.90; mixed P 2–8 ≥ 0.90; reselect ≥ 0.90 | 0.50–0.57; 0.12–0.50 | 0.69–0.81 (A2); selection near 1/P for P ≥ 3; reselect at chance |
| logic | induced operations (§4.1) | ≥ 4 functions under one law, selected by slow state, held-out inputs | — | untested |
| composition | one operation's output starts the next; needs new results held (§4.4) | chain(4) ≥ 0.9; chain 1–2 → 4 ≥ 0.8; tp_heldout ≥ 0.8 | 0.99 / 0.35–0.52; 0.29–0.35 | 0.52–0.61; bindperm held-out 0.32–0.33 |
| clean-up [SPEC] | basins of nonlinear $\Phi$ on $W+S$, **if they exist** | if basins exist: chain(8) ≥ 0.9 and recovery from mid-sequence noise; if not, reported as a negative | 0.13–0.52 | untested |
| uncertainty | $K$ keeps candidates reachable (§1.1) | evidence(n, q) within 0.05 of the ideal observer; calibration error ≤ 0.05; vs matched GRU | — | untested |
| decision | the reachable set collapses and persists (§4.5) | choice stable over w = 8 steps and robust to sub-threshold perturbation | — | untested |
| relational inference | constraints propagate through $S$ in input-free steps | connect: h = 1 ≥ 0.95; h = 2–3 improves with 0 → 4 → 16 input-free steps, beyond baselines | — | untested |
| internal thought | $\Phi$ runs with no input over what $S$ holds | two-hop retrieval improves with input-free steps; replayed content decodable and causally used | — | untested |

Regulation (the homeostatic term in $m$) is monitored as boundedness and diversity of activity, not scored.

## 6. What is deliberately left out

**Oscillation, complex numbers and dense coupling are not part of the core.** They return only if a task shows they help, with the exact real-valued equivalent run alongside. Registers, controllers, decision units, named neurotransmitters and anatomical blueprints are not provided; if any appear, they appear as behavior shown by intervention.

**What `brain/` contributes, and what is declined.** `brain/UNDERLYING-ANALYSIS.md` assembles 15 disciplines into one machine $M=(S,R,H,o)$: storage, a retention buffer, $K$ latched slots with value-of-holding entry and Belady release, and an occupancy monitor.

| | Items | Reason |
|---|---|---|
| **adopted** | the causal presence test (§4.4); release as its own operation (§11, Q8); the modulator split (§4.3); the hold criterion (§8.5) | each sharpens a test or a derivation without adding a module |
| **declined inside the medium; built as the comparison** | slots $H$, retention buffer $R$, value-of-holding head, monitor | inside RDM each would be a supplied module discounted by H1/H4. Sprint 3b showed the failure they target (selection, §4.4) is real, so they form the HPT (§7), the yardstick for the slot-free now-key |
| **corrected** | the hold–update bound (1,399 → 48 steps at D = 64; §4.4); "fixed dynamics" holds only for linear time-invariant systems; storage vs presence needs the activated-storage case | |
| **reserved** | an active held state | only if the now-key (§4.4) fails where HPT slots succeed (§7) |

**Oscillatory and "harmonic" proposals (2026-12-10 reviews).** One proposal reparameterizes $S$ as a bank of frequency bands, $S_{ij}(t)=\sum_k\mathrm{Re}(a^k_{ij}e^{i\omega_kt})$, with a phase-sensitive delta write $\Delta a^k_{ij}\propto\eta\,\varepsilon_iz_je^{-i\omega_kt}$. Intermodulation products would carry composition, and phase–amplitude coupling would carry relevance. Status: **a conditional arm (H-S), not core.**
- **The state-cost argument was backwards.** $K$ complex bands per edge is $2K\times$ the state of a scalar $S$, not less. Capacity may rise with $K$; state and compute certainly do.
- **Composition by intermodulation is untested hope.** The UCA fabric had oscillators, supplied rotations and SO(4) operators. Rotation solved chains in distribution, and nothing solved held-out combinations (§3). Products at $\omega_a\pm\omega_b$ are a form, and the SO(4) lesson is that form is not operation.
- **PAC as relevance** fails for the reason in §4.3.
- **Entry conditions.** H-S is built only after a specific failure of the current medium (the tag-margin curve, or chain(k) with a strong tag). It must then beat A2 matched on effective parameters, state reals **and** FLOPs per step, and pass a **phase-scramble ablation**: shuffle phases, or flatten frequency ratios, at matched energy. If scrambling does not hurt, the harmonics are not doing the work.

**Also declined, with reasons:**

| Proposal | Why not now |
|---|---|
| a global-workspace hub broadcasting a low-dimensional summary | a supplied integration module (H4), and non-local by design. The small-world arm (§8.1) tests whether integration limits anything first |
| one port-Hamiltonian or free-energy formulation replacing the separate terms | §4.2–§4.3 already derive the gain from one estimation problem (Kalman), and the remaining terms (retention, homeostasis) are measured separately on purpose. A rewrite would be justified by a failure the current terms cause; none is known |
| training a self-model with a closure loss | it would supply the variable that §10 tests for. As a labelled supplied arm it is allowed, but it is never evidence for §10 |
| truncated BPTT or implicit gradients | an engineering need at longer horizons, not yet: episodes are short. Revisit when episode length makes full BPTT the bottleneck |

**The multiscale framework (`../archive/2026-12-11-pre-core-nagare/Multiscale Recurrent Neural Dynamics.md`, MAPD; reviewed 2026-12-10).** It proposes:
- the state $X=(z,S,W,m)$ and effective connectivity $C=A\odot(W+S)\odot G(m,z)$, under stochastic dynamics;
- representations $q=\Psi(X_{t-\Delta:t})$ read from the recent trajectory;
- memory defined as a change in future dynamics, and thought as $\Psi(\Phi_\tau(X,0))$;
- research targets: interacting populations, regulation without content, and endogenous transformation.

**Verdict: it does not call for reshaping Nagare**, because it restates Nagare's state object more generally. RDM-01 already is $X=(z,S,m,W)$ with $C=A\circ(W+S)$ scaled by a modulator gain (§4). MAPD adds vocabulary and several good definitions. It does not add a mechanism or a prediction specific enough to fail. Its own §13 ("everything else is a candidate functional property") and §14 say so: it is a frame, and Nagare is one theory inside it. Its sources are real and fit their claims (Vyas et al. 2020; Stokes 2015; Schmitt et al. 2017; Halassa & Kastner 2017).

| MAPD item | Use in Nagare | Status |
|---|---|---|
| latent accessibility: $\Psi_z(z_t)\not\approx q$ but $\Psi_z(\Phi_\tau(X_t,u_*)_z)\approx q$ for a content-neutral $u_*$ | the ping test in `probes.basin` and `probes.latent` | **run:** A2 fails (0.13–0.17); the key recovers 1.00 (§4.5) |
| closure: $\Psi(\Phi(X,u))\approx f(\Psi(X),u)$ across micro-realizations | the operational test for a higher-order variable | **adopted** in §10 |
| stability relative to content | replaces "find a basin" with a content-relative criterion | **adopted** in §4.5 |
| regulation without content: $C_{rs}=g_{rs}(m)\,\bar C_{rs}$ | a selection mechanism in which one population sets the gain of another's read without carrying the item | **proposed** as arm A2-pop, after A2Nr |
| endogenous construction | already the internal-thought row of §5 and Stage 06 | unchanged |

**Declined or deferred:**
- **Populations as the organizing unit, now.** The measured bottleneck is selection inside one population. Adding populations first would add parameters without targeting it. A2-pop tests the one population-level mechanism that bears on the failure.
- **The stochastic term $\Sigma\,dB_t$.** It is kept implicit: §1.1 uses noise for the kernel view, and no task needs it yet.
- **Harmonics and phase.** These stay conditional (H-S above).
- **The consolidated definition of cognition.** It describes; it does not claim anything testable. It is not adopted as a principle.

## 7. The engineered reference: the Held Present Transformer

### 7.1 Architecture

The earlier reference design (a GRU controller with rotation transforms) was never built. It is replaced by the **Held Present Transformer** (`brain/traditional-ai/DESIGN.md`; reference code `code/hpt.py`, unit tests 5/5). The HPT gives each capability of §4.4 its own carrier:
- **storage** $S$: a Gated DeltaNet matrix;
- **retention** $R$: a sliding window;
- **slots** $H$: $K$ latched vectors, with entry and release heads scored by one value-of-holding head;
- **monitor** $o$: occupancy, age and reliability of the slots.

It is the engineered answer to the failure §4.4 measured, so it is the yardstick for the now-key.

| | HPT slots | Nagare now-key (A2Nr) |
|---|---|---|
| carrier | separate vectors $H$, copied in once | the same $S$, written under $c$ |
| selection | entry gate on value of holding | relevance window $g$ (oracle, then learned) |
| protection | exact: $H$ is untouched unless entry or release fires | approximate: $c$'s entries are also written by pair storage |
| release | a separate head | overwrite by the next write under $c$ |
| items current at once | $K$ | one per now-pattern |

**Predictions [PRED].**
1. HPT with $K=1$ and an oracle entry signal solves mixed-P distraction at every P and reselects. With a learned value-of-holding head, its accuracy measures how learnable relevance is in that architecture.
2. If A2Nr comes within 0.05 of HPT-K1, slots add nothing at this scale and Nagare needs no second carrier. If HPT wins, the gap is the price of a single carrier.
3. Gated DeltaNet alone fails distract(16) (0.10–0.14 over a learning-rate and length sweep, one and two layers; §12). Any HPT advantage on these tasks must therefore come from the slots, not its storage.

Matched on effective parameters within 15% where possible; otherwise the gap is reported with compute and state reals.

### 7.2 Teacher protocol

- **Distillation on outputs only:** $\mathcal L=\mathcal L_{\text{task}}+\lambda(t)\,\mathrm{KL}(y_{\text{ref}}\Vert y_{\text{med}})$. Hidden states are never aligned.
- **Schedule:** λ falls from 1 to 0 over the first half of training.
- **Credit:** beat the untaught twin by +0.10 absolute, with the 95% paired-bootstrap CI above 0 [placeholder, fixed at preregistration], and pass §8.4.
- **Fallback only.** The primary experiments use no teacher. Every taught result is reported beside its untaught twin.

## 8. Experiments

### 8.1 Mechanism ladder

| Arm | Contents | Status [DEV] |
|---|---|---|
| A0 | activity only: $z$ with fixed sparse $W$ | fails binding, as predicted |
| A1 | A0 + fast synapses $S$, Hebbian write | binds at P = 4, fails at P = 8 |
| A2 | A1 with the delta write | **primary reference** |
| A3s / A3h | A2 + modulators (smooth / step gate on surprise) | protects stored content; blocks the holding tag |
| A3s_perturb | A3 with the input-free-rollout error | declared arm |
| A3k | A3 with the Kalman-form gate (§4.3) | proposed |
| A3sF | A3s with the gate floored for $k$ steps after the query token (oracle) | 0.61 (0.50–0.76): partly restores the tag (§4.4) |
| A2T | A2 + tag write $\eta_T\,g^{\text{rel}}_t\,(z_tz_t^\top)\circ A$ with oracle relevance | 0.77, equal to its random-timing control: not relevance (§4.4) |
| A2Tshift / A2Trand / A2Tanti / A2Tdir / A2Tl | controls: random timing; norm-matched random write; negated; directed $z_{t+1}z_t^\top$; learned gate | 0.77 / 0.70 / 0.71 / 0.63 / run |
| A3d | A3s whose modulator also reads its own drive $d_i$ (§4.3) | 0.50: learns nothing in 1,500 steps |
| A3e | A3d + a per-synapse eligibility trace applied by a third factor (§4.3) | deferred: A3d gave it nothing to build on |
| **A2N / A2Nl / A2Nshift** | now-key write (§4.4), oracle / learned / random window, **no read** | 0.69 / 0.61 / 0.53 selection at P = 2; P-dependent |
| **A2Nr / A2Nrl / A2Nrshift** | now-key write **and read** $\beta(W+S)c$ | see §4.4 |
| A2-pop | two populations; one sets the gain of the other's read, $C_{rs}=g(m)\bar C_{rs}$ (§6, MAPD) | proposed, after A2Nr |
| **A2-frozen** | A2 with $W$, $\phi$ and $\mu$ left at random initialization; only the encoder, decoder and scalar gains are trained (§4.6) | binding 1.000; distract(16) ≈ 0.50, no pointer (§4.6) |
| H-S | frequency-structured $S$ (§6) | conditional: only after a specific failure, with a phase-scramble ablation |
| A3c | A3 with a continuation write target $z_{t+1}$ | demoted: §4.4 shows the value need not be held |
| leak, latch | slow units; surprise latch | failed; kept as declared arms |
| small-world | A3 on a Watts–Strogatz graph of the same degree | proposed |
| ablations | frozen $S$; linear $\phi$; constant $m$; pairwise combinations (§8.3) | |
| R | HPT (§7); gated DeltaNet (1 and 2 layers); GRU; dense-$W$ A3 | GDN fails distract(16) at 0.10–0.14 after a sweep; GRU run; HPT pending |

Every A-arm is a flag on one class (`nagare/rdm/medium.py`).

**Why a small-world arm.** On a ring of degree 8 with N = 64, cutting the medium into two arcs severs only 20 of 256 edges, and the diameter is 8 steps [DERIVED]. Rewiring a few edges at the same degree keeps neighbourhoods sparse while cutting path length to about log N. Prediction: binding unchanged; integration measures (OIF I1, I3) rise.

**What the dense-$W$ arm decides.** If dense-$W$ A3 matches A3, locality is free. If it beats A3, the locality requirement is doing harm.

**Matching rule (fixed before any run).**
- A0–A3 share $N$, encoder and decoder, and differ by at most 7 parameters.
- Parameters are counted as **effective**: $W$ counts only its live entries (RDM-01: 2,633 effective of 6,217 stored).
- External baselines are matched within 15% on effective parameters.
- State is matched separately by A0@576 ($N$ = 64 + 512).
- Training steps and recurrent steps are equal across arms.
- **Compute is reported for every arm:** FLOPs per step, wall-clock per step and peak memory. Parameter counts hide compute differences: UCA's dense coupling cost 85–95% of the compute for no gain. An arm that wins only at higher compute is reported as such.

**Readout constraints.** The decoder is linear and reads only $z$ at the query step. Pairings are fresh per sequence. Capacity is tested beyond training (train P ≤ 4, test P = 6, 8).

**Composition diagnostics.** At each operator, $\lVert z\rVert$, $\lVert S\rVert$ and the one-step Jacobian's largest singular value are logged. This separates representation failures from dynamical instability.

### 8.2 Epistemic rule

Results from the engineered reference and DeltaNet are never evidence that anything emerged. They are the ceiling.

**Confirmatory vs exploratory.** The §5 table, the arm ladder and the seven stages make a wide grid. With three development seeds per cell, that grid invites false discoveries. So two kinds of run are kept apart:
- **Confirmatory runs** are preregistered (code hash, thresholds, analysis) on ≥ 10 fresh seeds. They are limited to the §8.3 reduction test on the tasks predicted to co-fail, plus at most a few named predictions per stage (currently: the tag-margin curve, §4.4; the basin test, §4.5; the chain-vs-tag prediction, §8.5).
- **Everything else is exploratory.** It is labelled [DEV], uses development seeds and decides what to preregister next. It never counts as evidence.

### 8.3 The reduction test

One loop predicts a specific ablation profile; separate mechanisms predict dissociations. Each ablation is run acutely and retrained:

| Ablation | Predicted to fail together | Predicted to survive |
|---|---|---|
| no write ($\eta=0$) | memory, context-from-history, holding, composition, clean-up of stored items | single-step mapping; boundedness |
| constant gate ($m$ fixed) | protection of stored content, doubled delay | memory and context on clean sequences |
| linearized $\phi$ | clean-up, decision | memory, context, holding |
| lesion the $S$ entries that store item $i$ | recall of $i$ **and** clean-up of $i$ **and** holding of $i$ | the same for other items |
| lesion the post-retrieval tag $I$ (§4.4) | holding of the queried item (→ $1/P$) | recall when queried directly |

**Targeting the item lesion.** Writes are explicit, so the entries storing item $i$ are those written during its presentation, ranked by write magnitude. A matched random lesion of the same size and total magnitude runs alongside. A surviving clean-up counts against the reduction only if the lesion removed ≥ 90% of the write magnitude attributable to item $i$.

**The linearized arm** replaces $\phi$ with the identity. The system stays nonlinear (the write is bilinear, $m$ depends on state), so attribution uses the full factorial of linear $\phi$, frozen $S$ and constant $m$.

### 8.4 Emergence tests

Measured with the OIF interventions, controls and calibration protocol. All of these are required together before calling anything developed:
- a restricted decoder succeeds without doing the work itself;
- removing interactions hurts more than matched random lesions;
- the same causally identified structure serves several tasks;
- identical inputs produce different induced operations in different contexts;
- intermediate results drive later computation without decoding;
- function returns after damage through the local laws;
- new tasks are learned without forgetting.

### 8.5 What would falsify what

The program makes four **independent** claims. A failure of one is reported against that claim only.

| Claim | Falsified by | Status [DEV] |
|---|---|---|
| **H1 shared adaptation law:** the capabilities develop under the one local write law | A1–A3 fail to bind, or a capability develops only after a second law is added | **weakened.** Binding under one law. Selection, release and reselection need the now-key: the same delta law, but a second write process with its own target, normalisation and a global gate. Reusable composition needs symbol recommit through the decoder. Under the strict reading these are second laws |
| **H2 shared representation:** storage, holding and clean-up of an item live in the same synapses | §8.3 ablations dissociate | **supported, with a cost.** Stored pairs and the now-key slot share the same synapses; the slot carries held content causally (presence 0.84–0.96) and the composition intermediate (transplant). Sharing is also the measured interference: release residue persists where the slot write is exact (D2). Clean-up is supplied by the decoder, not by basins (§4.5) |
| **H3 architectural advantage:** the medium does something matched models do not | GDN, GRU or the reference equal or beat it on every test | **not supported on selection and release; open on composition.** On the unified task set a state- and parameter-matched Gated DeltaNet is perfect on selection and reselection with no teacher, where N1s needs one; N1s leads on held-out composition (0.58–0.81 vs 0.18–0.48) with a supplied clean-up. One GRU-128 seed reaches 0.94. Industry benchmarks: §4.0 *Benchmarks* |
| **H4 emergent organization:** capabilities are not supplied | the capability depends on a supplied module or decoder shortcut | **not met by the reference.** Three things are supplied: the now-key association, a teacher for its gate in training, and a decoder clean-up (symbol recommit). Without a teacher the gate is learned on 1 of 3 seeds (N1) or 2 of 3 (N2). The research program from here is removing each supplied piece and finding the dynamics that produce its function |

**Implementation checks.** A3 was predicted to beat A2 on distractors. It does for distractors *before* the query (0.991 vs 0.843), and loses after it (0.50 vs 0.73). Surprise gating protects stored content and blocks holding: §4.3 explains both.

**The causal presence test.** Content $c$ is *present* at time $t$ when the computation at $t$ depends on $c$ with no input naming it. The instrument is the swap: replace the candidate carrier (here $I$, $z$ or $S$) with a donor's and check whose answer follows. Decodability alone is not presence: linear probes decoded the "value" from $S$ at 0.92, and the swap showed it was a pointer.

**The hold criterion.** For held content with readout $v_c$ over $[t_0,t_0+D]$, on whichever carrier holds it:
1. **persistence:** $|v_c^\top(x_{t_0+k}-x_{t_0})|\le\delta_p$;
2. **protection:** $\lVert v_c^\top\partial x_{t_0+D}/\partial u_{t_0+j}\rVert\le\delta_u$ for irrelevant input;
3. **releasability:** $\lVert v_c^\top\partial x_{t+1}/\partial u_t\rVert\ge\gamma$ at a release cue.

Persistence and protection without release is a stuck latch. A2 status: persistence holds in $S$; protection is partial (value distractors cost 0.09 more than blanks); releasability **fails**: on `reselectmix` A2 answers current and stale pairs at chance, and untrained-for-reselection checkpoints perseverate on the stale pair (0.68).

**Composition depends on holding new results [PRED].** chain(k) needs each intermediate result held while the next operator arrives. Two outcomes are distinguishable:
- **Tag suffices:** improving the tag margin raises chain(4) with no other change.
- **New results must be written (§4.4):** stronger tags raise distract(D) but leave chain(4) flat. Chain improves only when intermediate results are written into $S$ as new associations, or held actively.

Status [DEV]: no strong tag exists to run the first branch. The second branch is supported: writing each intermediate into the slot is what composes (0.99 on trained pairs, N1), and writing it in a reusable code is what generalizes (D3). Held-out composition was 0.32–0.33 for A2 and A3s.

## 9. Roadmap: seven media

Each stage establishes one capability by causal experiment, not by a benchmark gain. A stage opens only when the previous one passes on fresh seeds. OIF §11 lists the indicators that gate each stage.

| Stage | Medium | Question | Gate tests |
|---|---|---|---|
| 01 | associative | does local synaptic adaptation store and retrieve arbitrary associations? | binding(2/4/8), P = 6/8 beyond training, repeated keys, retention |
| 02 | contextual | does history change the operation on identical inputs, and does retrieved content stay usable? | role conflict, familiar re-binding, distract(16/64) before and after the query, doubled delay, tag-margin curve (§4.4) |
| 03 | compositional | do induced operations combine on unseen sequences without supplied operators? | §4.1 test, chain 1–2 → 4, tp_heldout, levels I1–I3 |
| 04 | decisional | do collective dynamics track evidence and then commit? | evidence(n, q), connect(E, h), basin test |
| 05 | developmental | do structures specialize, reorganize and recover? | lesion recovery, new tasks without forgetting |
| 06 | endogenous | does input-free activity perform new computation? | internal-thought row of §5 |
| 07 | reflexive | do representations of internal activity regulate the medium? | §10 |

**RDM-01 status [DEV].** Stage 01 passes in development. In Stage 02, stored content is held. Retrieved content is held by an emergent tag whose margin is modest (0.69–0.81).

**Functional ladder used from here on.** The stages above are measured through seven properties of one representation $q$, each tested by intervention, not decoding: storage (recoverable), expression (affects activity), **presence** (changing $q$'s content changes later computation with no new cue), holding (presence survives distractors), release (presence fades when irrelevant), reselection (another item gains presence), transformation (a present item yields a new one that is itself present). Presence is the transplant test of §4.4: $\mathcal P_q(\tau)=\mathbb E\,d\big(Y^{do(q=a)}_{t+\tau},Y^{do(q=b)}_{t+\tau}\big)$. Sprint 3b/4 found every combination: stored but not present (A2G trained on reselection: correct new content in the slot, $\mathcal P\approx0$), present but stale (A2Nr zero-shot).

### 9.1 RDM-02 candidate: interacting adaptive populations [SPEC → paused]

*Paused 2026-12-10:* on native runs the population topology (P0) and edge-gated populations (P2) gave nothing over A2, and clamping the learned gates to 1 changed nothing (STATUS). The core (`rdm/core.py`, arm N1) is the current design; this section stays as the specification to return to if the core's open problems (held-out composition, label-free relevance) need regulated communication.

The review of 2026-12-10 proposes moving from one homogeneous medium to $R$ interacting populations that share the same laws and differ in connectivity, timescale and plasticity, with no population assigned a role. It is adopted as the next substrate branch, opened after the now-key causal work (§4.4) closes. It keeps the core principle (activity writes the medium, the medium conditions activity) and changes only the organization.

**State.** $X_t=(z_t,S_t,m_t;\,W,A,T)$ over $N=\sum_rN_r$ units; $W$ is fixed during inference. There is no variable for a slot, a thought or a focus; those are properties of $X$ read by probes $q_t=\Psi(X_{t-\Delta:t})$ that are analysis tools, never modules.

**Transition (synchronous, from the committed state).**

$$C_t=A\odot(W+S_t)\odot G(m_t),\qquad z_{t+1}=(1-\alpha)\odot z_t+\alpha\odot\phi(C_tz_t+Bu_t),$$
$$S_{t+1}=\lambda\odot S_t+A\odot\frac{\eta(m_t)\,\varepsilon_t\,z_t^\top}{\epsilon_0+\textstyle\sum_{k\in\mathcal N_i}z_k^2},\qquad m_{t+1}=(1-\kappa)m_t+\kappa\,\sigma\big(a z_t+b\,\varepsilon_t^2+c\,R\,m_t+d\big).$$

Four regulated quantities, each with its own control: $\eta$ (how much relationships change), $\lambda$ (how long they last), $G$ (how much they currently influence activity), $\alpha$ (how fast activity moves).

**Choices this document fixes, with reasons from RDM-01 results.**
1. **The local target is "what my population did not predict".** For unit $i$ in population $r$: $d_i=(Bu)_i+\sum_{s\ne r}(C_{rs}z_s)_i$ and $\varepsilon_i=d_i-\big(A\odot(W+S)\big)_{rr}z_r\,\big|_i$. It is local, uses no oracle, and reduces exactly to RDM-01's $\varepsilon=d-(W+S)z$ when $R=1$. Gating a cross-population block to zero removes it from both the drive and the target, so a closed channel is neither heard nor learned from.
2. **The prediction uses the stored synapses ungated; the dynamics use gated ones.** Changing $G$ changes influence without rewriting the relationship. That is the separation the now-key experiments showed matters: in A2Nr the stored item was correct and the problem was its influence while writing (§4.4).
3. **Communication gain starts block-level and content-free.** $G=[g_{rs}(t)]$ with $g_{rs}=g_{\min}+(g_{\max}-g_{\min})\,\sigma(w^\top_{rs}[\bar m_r,\bar m_s]+b_{rs})$: $R^2$ scalars driven by population-mean regulatory state. A per-edge gain with a $z_iz_j$ term (the review's candidate) puts content into routing and costs one logit per synapse; it is arm M3e, not the default. Evidence for the default: one content-free scalar gating one pathway was enough to make the A2G slot switch (§4.4).
4. **Read and write may need opposite gates.** A2G worked mechanically only because one signal opened the write and closed the read. In RDM-02, $\eta$ and $G$ are regulated separately, so this anti-correlation must be learned. Whether it is learned is the M3/M4 question.
5. **Budget preserved.** 4 populations × 16 units, 6 local + 2 cross-population incoming edges per unit: 64 units and 512 directed synapses, as RDM-01.

**Ladder (factorial where it matters).**

| Arm | Change from previous | Isolates |
|---|---|---|
| M0 | RDM-01 A2 | — |
| M1 | 4 blocks, 6 local + 2 cross edges, same dynamics | topology (expected ≈ M0: a degree-8 ring with 2 long-range edges is close to small-world rewiring) |
| M2 | M1 + per-population timescales $\alpha_r$ | timescale heterogeneity (slow-unit arms failed in RDM-01, §4.4; keep a fast majority) |
| M3 | M2 + block gain $G(\bar m)$, feedforward $m$ | adaptive communication |
| M3e | M3 with per-edge gain | content in routing |
| M4 | M3 + recurrent $m$ ($R\,m$ term) | regulatory dynamics |
| M5 | M4 + per-population $\lambda_r,\eta_r$ | plasticity timescales |
| 2×2 | {M0, M1} × {no gain, gain} | topology vs communication interaction |
| refs | A2G (diagnostic control), HPT, GDN-2, GRU | engineered and conventional |

**Order of gates.** Stage 0 viability (bounded, noncollapsed) → binding → **presence** (transplant changes output) → holding → reselection → transformation → held-out composition → endogenous steps. No arm advances on decodability alone.

**Predictions [PRED].** (a) M1 ≈ M0 on every task. (b) Only arms with $G$ can reselect, and then only if the learned $g$ closes the old item's influence while $\eta$ is high: measure $\mathrm{corr}(g_{rs},\eta)$ at the switch. (c) If M3/M4 learn reselection, a content-free population (decoders at chance for item identity, lesion abolishes switching) appears without being assigned. (d) If no arm learns it from task loss, the gap is credit assignment, not organization, and the curriculum result of §4.4 decides the next lever.

**What it is and is not.** RDM-02 is still a recurrent network with fast weights. Any contribution must come from showing that sparse populations, local plasticity, heterogeneous dynamics and regulated communication develop organization (presence, release, reselection, closure) that matched GRU, GDN and HPT do not. Oscillations and harmonics are measured if they appear, never built in.

## 10. Higher-order dynamics [SPEC]

The question that links local activity to logic, thought and self-reference is whether the medium develops approximately autonomous higher-order variables. A candidate is a readout $q_t=\Psi(X_t)$ such that $q_{t+1}\approx G(q_t,u_t)$ with small error, **and** intervening on $q$ changes later activity as $G$ predicts. Closure without causal effect is a summary statistic; causal effect without closure is a lever. The tag of §4.4 is a first, humble instance of a variable the medium computes about its own contents ("which stored item is current"); whether it closes on itself is untested. Measurement and timing are as in OIF O1–O3; it is not attempted before Stage 04. **Operational test (from MAPD, §6): closure.** A candidate $q=\Psi(X)$ is a higher-order variable when $\Psi(\Phi_\tau(X,u))\approx f(\Psi(X),u)$ holds across different microscopic states that share the same $q$, and intervening on $q$'s physical realization changes later computation as $f$ predicts.

## 11. Open questions

Items 1–7 decide the theory; 8–10 are implementation; 11–12 are speculative.

**Decisive for the theory**
1. **Step or smooth gate?** "Write when surprised" and "write in proportion to surprise" differ under graded surprise.
2. **Where does relevance come from?** Holding writes need it (§4.3). Can it be learned by a local three-factor rule rather than backprop, and without oracle labels? One local proxy has failed. If $\eta_0$ does most of the work, the gate is regulation, not selection. *Sprint 3b:* timing writes to an oracle relevance signal adds nothing over random timing (A2T = A2Tshift, 0.77), and a modulator that reads its drive learns nothing (A3d, 0.50). For the now-key, relevance timing does matter (A2N 0.69 vs A2Nshift 0.53 at P = 2), so the question moves there.
3. **Persistent surprise.** Under sustained novelty the surprise gain stays open and overwrites $S$. Does the homeostatic term close it, and at what cost?
4. Do delta-written synapses in a saturating medium form usable basins (§4.5)? *Answered for RDM-01 as trained:* no. One contracting attractor (ρ 0.87–0.94) that erases item identity; a neutral ping recovers nothing (§4.5).
5. **How does the delta rule build the tag, and is it strong enough?** The tag-margin model (§4.4) predicts how accuracy falls with more stored pairs. If the emergent tag is too weak, does a direct retrieval-tag write (a′) fix it, and is a′ still "one law" under the §8.3 test? *Sprint 3b:* not strong enough. The competition model is falsified in the faster-collapse direction (§4.4); the pointer is diffuse and has no small subspace.
6. Does composition generalize without supplied group structure?
7. **Does Nagare ever need an active held state?** Activated storage holds what is already stored. Composition needs new intermediate results (§4.4, §8.5). That is where an active state, or a write of each new result into $S$, should first become necessary. *Partly answered by the core (Core report §3.3a):* writing under the now-key carries a never-stored intermediate across four empty steps (0.99 on trained operator pairs). Whether that intermediate is a reusable representation is the intermediate-transplant test.

**Implementation**

8. **Release.** RDM-01 resets $S$ between episodes, so it never has to drop a tag. Under continual input it must. What signal releases a tag (context change, unexpected uncertainty), and do stale tags cause perseveration-like errors? *Now first-order:* within one episode, A2 cannot reselect (chance between current and stale) and perseverates zero-shot (0.68 stale). The now-key makes release an overwrite; HPT makes it a head.
9. Can surprise stay local and still tell relevant from irrelevant input, at acceptable cost from sparsity?
10. What is the smallest unit for which the loop works, and how many timescales are needed?

**Speculative**

11. When internal activity runs with no input, does it produce useful new computation or only replay?
12. At what point, if ever, does the medium's prediction of itself become a model it can act on?

## 12. RDM-01 development record [DEV]

Full report with per-seed tables and probes: `../archive/2026-12-11-pre-core-nagare/Nagare-RDM-01-Development-Report.md` (§1–§8 first pass; §9 Sprints 1–3). N = 64 scalar units on a degree-8 ring, 2,633 effective parameters, 1,500 training steps, linear readout from $z$ only, seeds 100–102. Development results, never evidence.

| Test | A0 | A1 | A2 | A3s | GDN | GRU | A0@576 |
|---|---|---|---|---|---|---|---|
| binding(8) pair-correct | ≈ 0 | 0.000 | **1.000** | **1.000** | **1.000** | 0.00–0.01 | ≈ 0 |
| capacity: train P = 2–4, test P = 8 | 0.01–0.03 | 0.22–0.25 | **0.92–0.94** | 0.85–0.91 | 0.47–0.98 | 0.06–0.07 | 0.01–0.03 |
| recall 120 → 240 | — | — | 1.000 | 1.000 | — | — | — |
| distract(16) | — | — | **0.69–0.81** | 0.48–0.53 | 0.11 (untuned) | 0.10–0.13 | 0.24–0.48 |
| chain(4) | — | — | 0.52–0.60 | 0.52–0.61 | — | — | — |

**What is established.**
- **H1 passes in development.** Local synaptic writing binds with no supplied bind operator, and capacity transfers beyond training (P = 8 at 0.92–0.94 after training on 2–4 pairs). The write rule, not extra state, does the work: state-matched A0@576 fails.
- **Binding is not an advantage.** Gated DeltaNet ties it, with less state.
- **Holding retrieved content works through a tag** (§4.4).
  - Freezing writes after retrieval costs A2 0.35.
  - Resetting $z$ before the operator costs nothing, and swapping $z$ transfers nothing.
  - Swapping the post-retrieval increment transfers *which pair* is answered, not the value.
  - Retention decay and think-step erasure are ruled out (C3 = C2; C4 = C0).
- **The surprise gate blocks the tag.** A3s has no pointer: 50/50 under every swap. That is why A3 beats A2 before the query and loses after it.
- **Failed remedies, kept as declared arms:** slow units (0.54; all slow destroys binding, 0.07); surprise latch (0.49–0.55); longer training (0.53).
- **Composition is open:** chain(4) 0.52–0.61.

**Sprint 3b [DEV] (report §9.8).**
- **Four capabilities separated.** Storage, addressing and utilization work at every P; selection fails (near 1/P from P = 3). The tag-margin model is falsified in the faster-collapse direction.
- **The pointer is latent and distributed:** it lives in $S$, survives 120 input-free steps, has no small subspace, and is hurt by content, not time.
- **Relevance timing does not help writes into storage** (A2T = A2Tshift = 0.77); A3d learns nothing; A3sF partly restores A3s.
- **No item basins:** one contracting attractor; a neutral ping recovers nothing; the key recovers everything (§4.5).
- **Binding is the law's; the pointer is the outer loop's** (A2-frozen: 1.000 vs 0.50).
- **Reselection and held-out composition fail** (chance; 0.32–0.33).
- **The now-key works with oracle timing:** selection 0.86 / 0.67 / 0.51 at P = 2 / 3 / 4 (A2 0.59 / 0.39 / 0.30), pointer 0.75. It failed with learned timing at 1,500 steps and perseverated; both are fixed in the core by oracle fading plus reselection (§4.4, Core report).
- **Gated DeltaNet fails distract(16)** after a sweep, with one or two layers.

**Next (after the core report; the Sprint 4 list it supersedes is kept in the Core report §4).**
0. **Done:** release decomposition (Sprint 4); the core N1 with learned timing (fading + reselection): selection 0.96 / 0.77 / 0.40 at P = 2 / 4 / 8, reselection 0.84 / 0.09, presence 0.96 (Core report).
1. **Composition generalization.** Held-out operator pairs 0.43 vs 0.99 trained. Tests: single-operator supervision; intermediate transplant (does op_b act on whatever intermediate is present?).
2. **Timing:** D = 0 fails; mixed-delay training.
3. **One checkpoint for every capability** (selection, reselection, presence, composition) instead of separately trained models.
4. **Confirmation** of selection, reselection and presence on fresh seeds once the protocol is frozen (Core report §8).
5. **Label-free regulation:** replace the fading teacher (a QUERY detector, a three-factor eligibility trace); then question the designated now-pattern itself (H4).
6. HPT-K1 vs N1 at matched budget; RDM-02 only if items 1–5 need regulated communication.
