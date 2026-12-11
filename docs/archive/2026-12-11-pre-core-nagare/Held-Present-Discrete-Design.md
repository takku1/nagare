# Held Present: discrete mathematical design (HP-D v0.1)

> **Holding content through distraction reduces to two discrete parts: a latch per slot (copy or overwrite, one bit) and a relevance classifier that sets the bit. Uniform slowness and surprise-only gating provably cannot replace either part. A monitor of slot occupancy is needed to use more than one slot.**

Status: **v0.1, five propositions with proofs and a numerical check of each (toy systems, not Nagare).** Date: 2026-12-10. Formalizes `Held-Present-Concept.md` (H1–H5). Code: `nagare/experiments/heldpresent/hp_verify.py` → `nagare/results/heldpresent.json` (deterministic, CPU, ~15 s). Labels: [PROVED] (proof below), [CHECKED] (numerical check of a proved statement), [PRED] (untested on Nagare).

| # | Statement | Status | Check |
|---|---|---|---|
| P1 | A linear time-invariant system with an affine readout holds content against worst-case distractors only for a window $W \le 1 + \log_2(G/\gamma)$ | PROVED | E1, E1c |
| C1 | A leaky unit: content weight below distractor weight whenever distraction lasts as long as presentation | PROVED | E1b |
| P2 | A gate that is a function of surprise alone holds the cued item with probability $\le 1/V + 1/(D+1)$ | PROVED | E2 |
| P3 | A latch plus a relevance gate meets the hold criterion exactly; loss comes only from gate errors, $\Pr[\text{hold}] \ge (1-\varepsilon)^D$ | PROVED | E3 |
| P4 | Composition over $k$ steps is exact with an isometric hold-and-update and decays with any contraction or noise | PROVED (small-noise) | E4 |
| P5 | Without occupancy information, entry into $K$ slots overwrites held items at the birthday rate; with it, never for $m \le K$ | PROVED | E5 |

It also explains, with no new parameters, why both of Nagare's failed Stage 02 remedies failed (§6.1).

---

## 1. Setting

**Time and alphabet.** Discrete time $t \in \mathbb N$. A finite codebook $\mathcal C = \{c_1,\dots,c_V\} \subset \mathbb R^d$ of unit-norm codes, plus a blank $0$ and control tokens (CUE, QUERY, RELEASE).

**Task family $\mathrm{HOLD}(V, D, [T_{\min}, T_{\max}])$.** At $t_0$ a content $c \in \mathcal C$ is marked as needed (by a cue or by a query that retrieves it). Then come $D$ steps of distractors drawn from the *same* codebook, mixed with blanks. At a recall time $T \in [T_{\min}, T_{\max}]$, not known in advance, the system must output $c$. Distractors from the same set are the hard case: no fixed filter can separate them from the content by what they are, only by when and why they arrived.

**System.** A map $X_{t+1} = F(X_t, u_t)$ with readout $y_t = \mathrm{argmax}_a\, (R X_t + b)_a$. $X$ splits into fast state $z$ (the candidate present), slow state $S$ (storage) and regulators $m$, as in OIF §1.

## 2. The hold criterion (discrete form)

**Definition 1 (hold).** Let $v_c$ be a fixed readout direction for content $c$. A system *holds* $c$ over $[t_0, t_0+D]$ with tolerances $(\delta_p, \delta_u, \gamma)$ if:

1. **Persistence:** $\;|v_c^\top (z_{t_0+k} - z_{t_0})| \le \delta_p\;$ for all $k \le D$;
2. **Protection:** $\;\big\| v_c^\top\, \partial z_{t_0+D} / \partial u_{t_0+j} \big\| \le \delta_u\;$ for every irrelevant input $u_{t_0+j}$;
3. **Releasability:** $\;\big\| v_c^\top\, \partial z_{t+1} / \partial u_t \big\| \ge \gamma\;$ at a release step $t$.

Exact hold is $\delta_p = \delta_u = 0$, $\gamma > 0$. Items 1–2 without 3 are a stuck latch; 3 without 1–2 is ordinary input tracking.

## 3. The Held Present Machine (HPM)

The minimal construction. Everything except the free state is discrete.

**State.** $X_t = (f_t,\; h_t^{1..K},\; o_t,\; S_t)$:

| Component | Space | Meaning |
|---|---|---|
| $f_t$ | $\mathbb R^F$ | free fast state (tracks input, computes) |
| $h^k_t$ | $\mathbb R^d$ | slot $k$ content, $k = 1..K$ |
| $o_t$ | $\{0,1\}^K$ | occupancy bits (the monitor, H5) |
| $S_t$ | $\mathbb R^{N\times N}$ | slow storage (the Nagare write) |

**Gates.** A relevance function $\rho: (f_t, u_t, o_t) \mapsto (g_t, r_t) \in \{0,1\} \times \{0,1\}^K$ gives an entry bit $g_t$ ("this content is needed") and release bits $r_t$ ("slot $k$ is done"). The entry target is the first free slot, read from the monitor:

$$e^k_t = g_t \cdot \big[k = \min\{j : o^j_t = 0\}\big], \qquad a^k_t = e^k_t \lor r^k_t \in \{0,1\}.$$

**Update (one step).**

$$f_{t+1} = \tanh(W f_t + B u_t + U h_t)$$
$$h^k_{t+1} = (1 - a^k_t)\, h^k_t + a^k_t\, \big(e^k_t\, L(f_t, u_t, S_t)\big) \qquad \text{(copy, or load / clear)}$$
$$o^k_{t+1} = (o^k_t \land \lnot r^k_t) \lor e^k_t$$
$$S_{t+1} = \lambda \odot S_t + \frac{\eta}{1 + \|\cdot\|^2}\, \varepsilon_t z_t^\top \quad \text{(RDM-01 write, unchanged)}$$

$L$ is the load map: the current input, or a value retrieved from $S$ by the current key (the case that fails in RDM-01). $U h_t$ makes held content available to the free computation (H2). Readout reads $f$ and $h$.

**The four laws of the concept, discrete:** infer = $f$ update; hold = the copy branch of $h$ with $a = 0$; write = $S$ update; regulate = $\rho$ and $o$.

## 4. Propositions and proofs

### P1. Superposition bound for linear time-invariant systems [PROVED]

*Setting.* $x_{t+1} = A x_t + B u_t$, readout scores $s = R x_T + b$, prediction $\mathrm{argmax}$. Content $c$ enters at lag $T$ (steps before recall); distractors are codes at lags $j < T$.

Write $M_t(a, b) = r_a^\top A^t B\, c_b$ for the score that code $b$ at lag $t$ contributes to class $a$, and

$$\Delta_t(c, d) = M_t(c,c) + M_t(d,d) - M_t(c,d) - M_t(d,c).$$

**Proposition 1.** Suppose the system recalls correctly at every recall lag in $[T_{\min}, T_{\max}]$ for every content and every distractor pattern. Then for every pair $c \ne d$:
- (a) $\Delta_t > 0$ for $t \in [T_{\min}, T_{\max}]$;
- (b) $\Delta_T > \sum_{j \in J} \Delta_j$ for every $T$ and every set $J \subseteq [T_{\min}, T-1]$ of distractor lags;
- (c) hence $\Delta_{T_{\min}+k} > 2^{k-1}\Delta_{T_{\min}}$, and if $|\Delta_t| \le G$ and $\Delta_t \ge \gamma > 0$, the window satisfies $W = T_{\max} - T_{\min} \le 1 + \log_2(G/\gamma)$.

*Proof.* (a) Take no distractors and content $c$ at lag $t$: correctness needs $M_t(c,c) + b_c > M_t(d,c) + b_d$. With content $d$ at lag $t$: $M_t(d,d) + b_d > M_t(c,d) + b_c$. Adding the two cancels the biases and gives $\Delta_t > 0$.
(b) Swap twins. Twin 1 is $c$ at lag $T$ with $d$ at every lag in $J$; Twin 2 is $d$ at lag $T$ with $c$ at every lag in $J$. By linearity the scores are sums of $M$ terms. Correctness of both, added, cancels the biases and gives $\Delta_T(c,d) > \sum_{j\in J} \Delta_j(c,d)$.
(c) Take $J = [T_{\min}, T-1]$ and induct: $\Delta_{T_{\min}+1} > \Delta_{T_{\min}}$, and each later term exceeds the sum of all earlier ones, so it at least doubles. With $\Delta \le G$ and $\Delta_{T_{\min}} \ge \gamma$, $2^{W-1}\gamma < G$. ∎

*Tightness.* A scalar unstable unit $x_{t+1} = 2x_t + u_t$ has $\Delta_t \propto 2^t$ and meets (b) exactly, so the bound cannot improve without further assumptions. A stable system has $\Delta_t \to 0$, so (b) fails for any window long enough. The cost of holding by superposition is dynamic range that grows exponentially with the window.

**Corollary 1 (leaky unit).** A unit $x_{t+1} = (1-a)x_t + a u_t$ that sees the content for $m$ steps and then a constant distractor for $k$ steps carries a content weight of $(1-x^m)x^k$ and a distractor weight of $(1-x^k)$, where $x = 1-a$. For $m \le k$ their ratio satisfies

$$\mathrm{SIR} = \frac{(1-x^m)\,x^k}{1-x^k} \le x^k < 1.$$

*Proof.* $m \le k \Rightarrow x^k \le x^m \Rightarrow 1 - x^m \le 1 - x^k$. ∎ No choice of rate lets the content dominate once the distraction lasts as long as the presentation. Heterogeneous rates only mix units that each obey the bound.

**Remark (storage escape, not proved).** With a *nonlinear* readout an LTI system escapes P1 by keeping a long enough copy of the whole input history and decoding it. Its dimension then grows with the window ($\ge d \cdot T_{\max}$ for a delay line), not with the number of held contents. That is storage, not a present: its cost scales with time, while the HPM's scales with what is held.

### P2. Surprise-only gating is bounded [PROVED]

*Setting.* Values are i.i.d. uniform over $V$ codes and independent of the past. The surprise is $s_t = \ell(u_t, \hat u_t)$ with the Bayes predictor $\hat u_t = \mathbb E[u_t \mid \text{past}]$. A single slot is overwritten whenever a gate $g_t = \phi(s_t)$ fires (possibly at random). $D$ distractors follow the cued item.

**Proposition 2.** For any gate $\phi$, $\Pr[\text{held} = \text{cued}] \le \dfrac{1}{V} + \dfrac{1}{D+1}$.

*Proof.* Values are independent of the past, so $\hat u_t$ is constant and $s_t$ is a function of $u_t$ alone. So $g_t$ has the same law at the cued step and at every distractor step: it fires with probability $q$, independently of position. The slot is correct if (i) the cued item fired and no distractor fired after it, probability $q(1-q)^D$; or (ii) a later distractor fired last and happens to equal the cued value, probability at most $1/V$. And $\max_q q(1-q)^D = \frac{1}{D+1}\big(\frac{D}{D+1}\big)^D \le \frac{1}{D+1}$. ∎

*The other direction.* If the needed item is *predictable* ($s_t$ small), a surprise gate never admits it. Surprise measures novelty and relevance measures future use; the two are statistically independent in this setting. The predictor can only escape P2 by representing the cue, i.e. by computing relevance under another name.

### P3. Latch plus relevance gate is sufficient [PROVED]

**Proposition 3.** In the HPM, suppose slot $k$ is loaded with $c$ at $t_0$ and $a^k_t = 0$ for $t_0 < t < t_0 + D$. Then:
- (a) persistence and protection hold exactly: $h^k_{t_0+D} = c$ and $\partial h^k_{t_0+D} / \partial u_t = 0$ for all $t$ in the window;
- (b) releasability: at a step with $e^k_t = 1$ and load $L = \tanh(\cdot)$, $\;\partial h^k_{t+1} / \partial u_t = \mathrm{diag}(1 - h^2) B_L$, which is nonzero whenever $B_L \ne 0$ and the unit is not saturated;
- (c) if the gate falsely opens on an irrelevant step with probability at most $\varepsilon$ independently per step, then $\Pr[\text{hold over } D] \ge (1-\varepsilon)^D \ge 1 - D\varepsilon$.

*Proof.* (a) With $a = 0$ the update is the identity on $h^k$, so the state is unchanged and its Jacobian with respect to anything outside the slot is zero, by induction over steps. (b) Differentiate the load branch. (c) The slot survives if and only if no false open occurs in $D$ independent steps. ∎

**Corollary 3 (soft gates leak).** If the gate is continuous with $a \ge a_{\min} > 0$ when closed, then retention after $D$ steps is $(1-a_{\min})^D$. Holding over $D$ steps needs $a_{\min} \lesssim \delta / D$: a soft gate must close to within $1/D$. That is a learnability constraint for gradient training (use a straight-through hard gate, or anneal to one).

**Consequence.** Holding reduces to *classification*: the HPM fails exactly when the relevance function $\rho$ errs. P1 and P2 say what cannot replace $\rho$ (time constants, novelty). P3 says nothing more is needed.

### P4. Composition needs exact holding [PROVED, small-noise]

*Setting.* chain($k$): a value $v \in \mathbb Z_M$ is held and updated by $k$ operators $v \leftarrow v + o_j \pmod M$. Represent $v$ as a phase on the circle; the update is rotation $R(o_j)$; the held vector is $x_{j+1} = \rho R(o_j) x_j + \sigma \xi_j$, with $\xi \sim \mathcal N(0, I)$.

**Proposition 4.** (a) If $\rho = 1$ and $\sigma = 0$ (an isometric hold and exact update), accuracy is 1 for every $k$. (b) Otherwise, to first order in $\sigma$, the phase error after $k$ steps is $\mathcal N\big(0,\; \sigma^2 \sum_{j=1}^k \rho^{-2j}\big)$, and

$$\mathrm{acc}(k) \approx \mathrm{erf}\!\left(\frac{\pi/M}{\sqrt{2\sigma^2 \sum_{j=1}^{k} \rho^{-2j}}}\right).$$

That is decreasing in $k$; for $\rho < 1$ the variance grows like $\rho^{-2k}$, so the horizon is only logarithmic in $1/\sigma$.

*Proof.* (a) Rotations compose exactly. (b) After $j$ steps the amplitude is $\rho^j$; the tangential noise added at step $j$ shifts the phase by $\sigma \xi / \rho^j$ to first order, and the independent shifts add in variance. Decoding is correct when $|\text{phase error}| < \pi/M$. ∎

This is prediction P2 of the concept in exact form: composition accuracy is bounded by hold quality.

### P5. The monitor is necessary for more than one slot [PROVED]

**Proposition 5.** Load $m$ items into $K$ slots, one per step. (a) If the slot choice is independent of occupancy, then $\Pr[\text{no overwrite}] = \frac{K!}{(K-m)!\,K^m}$, and the expected number of held items destroyed is $\sum_{i=0}^{m-1} \big(1 - (1-1/K)^i\big)$. (b) With the occupancy bits, using the first-free-slot rule of §3, there are no overwrites for $m \le K$.

*Proof.* (a) The birthday count. Before the $(i{+}1)$-th entry the expected fraction of occupied slots is $1 - (1-1/K)^i$, and summing these gives the expectation. (b) Immediate from the first-free-slot rule. ∎

So occupancy is the minimal monitor: $K$ bits that are about the present, not about the world, and that causally regulate entry. That is H5 in its smallest form.

## 5. Numerical checks

All in `hp_verify.py`; numbers from `results/heldpresent.json`.

| Check | Setup | Result |
|---|---|---|
| **E1** (P1, average case) | $N=64$, 8 codes, $d=16$, recall at $T \in [4,24]$, ridge readout trained on the task itself; chance 0.125 | no distractors: uniform leak 0.05 → 1.000, leak 0.3 → 0.814, log-spaced leaks → 1.000, random orthogonal ($r=0.99$) → 0.554, 4-slot shift register → 0.134 (storage horizon too short). Distractors on 25% of steps: 0.289 / 0.169 / 0.785 / 0.284 / 0.123. On 50%: 0.246 / 0.139 / 0.607 / 0.219 / 0.131 |
| **E1c** (P1b, worst case) | one distractor in the window; both swap twins must be correct | pair-correct: uniform leaks 0.000 / 0.000, log-spaced leaks 0.004, random orthogonal 0.036 |
| **E1b** (C1) | grid over rate $a$ and $m \le k \le 64$ | max of entry + retention = 1.000000000000 (bound 1) |
| **E2** (P2) | cued hold, 8 values, $L = 24$, $D \in [5, 21]$ | Bayes predictor: TV(cued, distractor surprise) = 0.011, i.e. sampling noise. Learned linear predictor: KS = 0.235 (it sees the cue token), yet the best surprise threshold scores 0.136, against chance 0.125 and the bound of $\approx 0.125 + 1/(D+1)$. Relevance gate: 1.000 |
| **E3** (P3) | HPM, $K=4$, $d=16$, $F=32$, gates set by the rule | persistence error 0.0; max $|\partial h / \partial u|$ = 0.0 (autograd); release sensitivity 1.471; accuracy 1.000 at $D$ = 4, 16, 64, 256 |
| **E4** (P4) | chain($k$), $M = 8$, $\sigma = 0.05$ | exact ($\rho=1, \sigma=0$): 1.000 at every $k$ up to 64. $\rho = 0.95$, measured (theory): $k=8$ 0.969 (0.970), $k=16$ 0.752 (0.771). $\rho = 0.85$: $k=8$ 0.755 (0.759), $k=16$ 0.273 (0.242). At $k = 64$ both floor near chance (0.167, 0.131), outside the small-noise range |
| **E5** (P5) | $K = 4$, 20,000 trials | expected overwrites, blind vs theory: $m=2$ 0.242 vs 0.250, $m=3$ 0.687 vs 0.688, $m=4$ 1.272 vs 1.266; with the monitor, 0 |

**Reading.** E1's average-case numbers are not zero: heterogeneous leaks reach 0.79 when distractors are sparse and random, because random distractors partly cancel. P1 is a worst-case statement, and E1c shows the worst case is reached, with near-zero pair-correct. E3 uses rule-set gates, so it checks the mechanism and not whether $\rho$ can be learned.

## 6. Nagare instantiation

### 6.1 The two failed remedies, explained

| RDM-01 arm | What it is in this design | Prediction | Observed [DEV] |
|---|---|---|---|
| `leak` (slow units, per-unit $\alpha$) | an LTI-like integrator per unit: C1 and P1 | cannot hold through same-set distractors; a quarter or all slow both fail; all-slow also blurs keys (C1 applied to keys) | 0.54 with a quarter slow; all slow collapses binding to 0.07 |
| `latch` ($\alpha_i = \sigma(c_i + w_p\,\mathrm{pred}_i^2 + w_e\,\varepsilon_i^2 + w_d\,d_i^2)$) | a gate built from the unit's own prediction, surprise and input: the P2 class | bounded near chance plus $1/(D{+}1)$ | 0.49 (1,000 steps), 0.55 (3,000) |

Caveat: the latch's $\mathrm{pred}_i$ term reads recurrent state, which could in principle carry the query. P2 rules out the design intent (gating on surprise and salience), not every weight setting the latch could reach. The observed result is consistent with P2 but does not prove it applies.

### 6.2 The design delta for Stage 02 [PRED]

The HPM written as Nagare flags, keeping RDM-01's write law and graph:

1. **Slots in $z$.** Reserve $K \cdot d$ units (e.g. $K=2$, $d=8$ out of 64) as slot units with the copy/load update of §3. The other units stay the RDM-01 medium ($f$).
2. **Relevance head $\rho$.** A small readout from $f$ to $(g, r)$: a hard gate trained with a straight-through estimator (Corollary 3), driven by the downstream loss only. In the failing task the right $\rho$ is "this step is the query", which the medium already represents, since retrieval works at 0.991.
3. **Load from storage.** On entry, $L$ = the value retrieved from $S$ at that step. This is exactly the content that cannot currently be held.
4. **Monitor.** Occupancy bits fed back into $f$ as input (needed only for $K > 1$).

**Prediction.** With this arm, after-query accuracy on the distractor-order test satisfies $\mathrm{acc}_{\text{after}} \ge (1 - \varepsilon_\rho)^D \cdot 0.991$, where $\varepsilon_\rho$ is the measured false-open rate of the relevance head. It falsifies the design if $\varepsilon_\rho$ is small and the arm still fails. If $\varepsilon_\rho$ is large, the bottleneck is learning relevance, which is then the right Stage 02 problem. Under P4, chain(4) should then rise with no other change.

**Departure from RDM-01's principles.** Hard gates and reserved slots add a discrete, non-local-learning component. RDM-01 restricts plasticity to local rules; the relevance head as specified is trained by backprop. Whether a local three-factor rule can learn $\rho$ is the follow-up question, not something this design claims.

## 7. Limits

- Every proof is about the stated idealized class (LTI with affine readout; i.i.d. values with a Bayes predictor; independent gate errors; small noise in P4). Nonlinear media with learned readouts are not covered by P1 (see the Remark), and correlated gate errors weaken P3(c).
- The checks verify proved statements on toys. They are not evidence about Nagare until §6.2 is run.
- The HPM shows sufficiency, not uniqueness. A continuous attractor with input gain modulated along held directions would satisfy Definition 1 with $\delta > 0$; the latch is just the cleanest exact case.

---

## Revisions from brain/ (2026-12-10, pending v0.2)

**Source:** verdicts in `brain/SYNTHESIS.md`.

P1–P5 are all kept. Additions proposed for v0.2:
1. scalar hold–update form of P1 with a check (`brain/analysis/hold_update_tradeoff.py`);
2. P3 generalized to barrier control with tunable depth (the Kramers escape time);
3. a retention buffer R_t with commitment at the edge of the window (`brain/phenomenology/ai/spec.md`);
4. a Belady / VoH release rule;
5. the parameter regime map (`brain/computational-psychiatry/ai/spec.md`).

**Notation:** ρ is reserved for relevance; λ for contraction.
