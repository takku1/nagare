# 04: Binding and phase coding: why binding plateaus at 0.41, and what a fair binding test looks like

Date: 2026-12-09. Inputs read: `uca-tests/unified-computational-architecture-rev13.md`, `osc/osc/tasks.py`, `osc/osc/models.py`, `osc/osc/tasks_geo.py`, `osc/experiments/preregistration_smoke.json`, `docs/current/UCA-Rev12-Smoke-Report.md`. Any claim not checked against a primary source is marked **[unconfirmed]**. Analytic numbers come from exact enumeration (script kept in a scratch folder, not the repo; it is easy to reproduce from the definitions below).

## TL;DR

1. **The 0.41 plateau is the key-blind Bayes ceiling.** If a model ignores the key and outputs the most frequent of the 4 shown values (ties broken at random), its expected accuracy on `tasks.binding(pairs=4)` is exactly **0.4121**. Every smoke model scored 0.397–0.416. No model shows evidence of binding any key to its value. The smoke report's reference point of "0.25 = guess one of four shown values" is wrong: values are drawn with replacement, so a random shown slot scores 0.344, and the best key-blind guess scores 0.412.
2. **Model B cannot do better, by construction.** It is linear time-invariant with a linear readout, so its logits are a sum of per-(token, position) terms. It can count values but cannot form a key × value conjunction. B tying the GRU (0.416 vs 0.414) means no model left the additive regime in 1,500 steps.
3. **The literature shows the same trap.** In Ba et al. (2016), small RNNs (20 units) sit at 60–62% error on associative retrieval with 10 values. That is the key-blind mode error for 4 pairs and 10 values (61.6%). The match is my inference, since the paper does not state K for the table. Widening to 50–100 units and training for far longer escapes the trap.
4. **Synchrony and phase binding in ML is supported for perceptual grouping** (object discovery), not for sequential key-value binding. In neuroscience, binding by synchrony remains contested and is currently disfavoured by the strongest critics.
5. **Phasor VSA (FHRR) gives the principled version of what rev13 wants.** Binding is elementwise complex multiplication, and unbinding multiplies by the conjugate of the query code. That yields a query-conditioned readout, and a sharp test of "relative orientation carries relational information": rotate the stored state against the incoming query and binding accuracy should fall off roughly as cos θ.

## Status against the current rev13 (§8 and §9 were added during this pass)

Rev13 §8 now records the key-blind plateau (0.561 at 2 pairs, 0.411 at 4, simulated). That agrees with my exact values of 0.5625 and 0.4121. §9 (rev13.1) adds FHRR-style **bind-write** (each input rotated by φ of the previous token) and **unbind-readout** (z·e^{−iφ[x_T]}). Unbind-readout is the query-conditioned readout this note calls Hk, so correction 6 is already implemented. What still applies to rev13.1:

- **Fairness of C2.** Bind-write hard-codes "bind to the previous token", a one-step adjacency prior that the conventional baselines lack. For C2 (binding4 ≥ best conventional + 0.10) to measure the substrate rather than the prior, add a conventional control with the same prior. Options: a GRU fed the bigram (x_{t−1}, x_t), or a GRU with a multiplicative input-gating term (H3-style shift × input). Rev13's own caution already flags the generality question; this is the matched-control version of it.
- **Key-blind floor still matters.** Rev13.1 confirmation numbers should be reported against the key-blind ceiling, and generalisation should be checked on `binding_graded` (distinct values, swap-twin pair-correct, §5). Its listed follow-ups (distractors, variable key-value gaps, multi-hop) are the right ones, and the swap twin is the cheapest proof that the answer depends on the pairing.
- **C4 is the dissociation test** (phase randomisation ≥ 0.30 cost, amplitude ≤ 0.05). Add the θ-sweep (§5, criterion 2) to show the dependence is on *relative* orientation. With unbind-readout the prediction is sharp: rotating the stored state by θ against the unbinding frame should cost accuracy as θ grows, while rotating both should cost nothing.

---

## 1. Why every model plateaus near 0.41

### 1.1 The task, exactly (`osc/osc/tasks.py::binding`)

- Keys: P distinct tokens out of 8. Values: P draws from 8 **with replacement**. The query key is uniform over the P shown keys. Sequence: `k1 v1 … kP vP QUERY kq`. The answer arrives one token after the query key (2 Euler substeps for the oscillators).
- Smoke budget: 1,500 steps × batch 64 = 96k sequences, lr 3e-3, about 7.2k parameters. The GRU's hidden width solves to about 39 under the matching rule (my arithmetic, not logged). The oscillators run 48 complex units, which is 96 state reals.

### 1.2 Expected accuracy of partial strategies (exact enumeration)

| Strategy (P = 4, 8 values) | Accuracy |
|---|---|
| Uniform over 8 values | 0.125 |
| Pick a random shown value-slot (no key info) | **0.344** (= 1/4 + 3/4 · 1/8) |
| **Mode of the shown values, no key info** (Bayes-optimal given the bag of values) | **0.4121** |
| Knows the binding of the last pair only, mode of the rest otherwise | 0.590 |
| Knows the query key's half (first two vs last two pairs), mode within the half | 0.5625 |
| Knows 2 of the 4 bindings | 0.781 |
| **Observed, all 6 smoke models** | **0.397–0.416** |
| Observed after an independent per-unit phase scramble | 0.336–0.377 (between random-slot and mode) |

Key-blind (mode) ceiling for other P and value counts V. Use this column as the floor in every binding table:

| P | 1 | 2 | 3 | 4 | 6 | 8 | 4 (V = 10) |
|---|---|---|---|---|---|---|---|
| mode, V = 8 | 1.000 | 0.5625 | 0.4531 | 0.4121 | 0.3632 | 0.3247 | 0.3835 |
| random slot | 1.000 | 0.5625 | 0.4167 | 0.3438 | 0.2708 | 0.2344 | 0.325 |

So the plateau is fully explained by an order-free value histogram, with zero information about which value belongs to which key. Any learned "partial structure" adds nothing measurable beyond the bag of values (0.415 vs 0.412 is within seed noise).

### 1.3 Why this is the attractor

- **Additive solutions are easy; conjunctions are not.** Model B (`linear=True`, activation readout) is an LTI system read linearly, so `logit_v = Σ_t w_v(x_t, t)`. That computes counts but cannot compute "value next to the key equal to the query". Its 0.416 equals the key-blind ceiling. The GRU, C, D, E and F *could* represent the conjunction, but in 1,500 steps they sat on the same additive solution. H3's analysis names the missing ingredient: a multiplicative interaction that gates storage on the previous token being key *a* and gates recall on the current token being *a*. Attention does this with QKᵀ, and S4D and Gated State Spaces without it fail associative recall (Fu et al. 2023, Table 2: AR accuracy S4D 86.0, GSS 78.0, H3 99.8, attention 100.0, random 25.0).
- **The answer must be computed in one step.** The query key is the last token, so the conjunction between it and the stored memory has to happen in one recurrence step (2 substeps). That favours gated architectures and is hard for near-linear complex dynamics.
- **Width and training both matter.** Ba et al. (2016), Table 1, give classification error on associative retrieval (letters as keys, digits 0–9 as values, `c9k8j3f1??c → 9`, 100k training examples, Adam, batch 128):

| Model | R = 20 | R = 50 | R = 100 |
|---|---|---|---|
| IRNN | 62.11% | 60.23% | 0.34% |
| LSTM | 60.81% | 1.85% | 0% |
| A-LSTM | 60.13% | 1.62% | 0% |
| Fast weights | 1.81% | 0% | 0% |

  The text says "a sequence of K character-digit pairs" without giving K for the table. Both printed examples use K = 4. **If K = 4, the key-blind mode error is 61.6%**, which matches every failing cell. That is my inference **[unconfirmed K]**. Their training-curve axis runs to about 140 × 5,000 updates (read from extracted figure labels), orders of magnitude beyond our 1,500. Our GRU (about 39 units) sits between their failing R = 20 and succeeding R = 50, and trained far shorter.
- **Capacity has to scale with the number of pairs, but that is not our bottleneck at P = 4.** Zoology (Arora et al. 2023) proves gated recurrences need Ω(N) bits to solve AR (Appendix H.6, via one-way communication complexity of the index problem, Jayram et al. 2008). Empirically, MQAR accuracy for gated-convolution and recurrent models needs model dimension to grow with sequence length and number of KV pairs, while attention does not (Section 4.3, Fig. 6). Schlag et al. (2021, Section 4.1) show an outer-product fast-weight memory with keys in d_dot dimensions cannot hold more than d_dot orthogonal associations, and retrieval fails once S > d_dot (Section 6.1.1). At P = 4 with 8 values the information needed is small: about 3 bits per pair plus key identity, under 20 bits in total. 39 GRU units or 96 oscillator reals are well above that. The binding failure here is optimisation and time, not capacity. Capacity becomes the binding constraint only when P grows toward the state size, which is what the graded design in §5 measures.

**Typical setups that succeed (for calibration):** Ba et al. LSTM with 50+ units, 100k examples, long training. H3 and Zoology use 2-layer models with d_model in the 64–512 range and many thousands of steps. Nothing in the literature I found suggests 1,500 steps is enough for a ~7k-parameter RNN to leave the key-blind plateau **[general expectation, not a sourced number]**.

## 2. Binding by synchrony and phase in ML

| Work | Mechanism | Tasks | Supports phase as binding? |
|---|---|---|---|
| Reichert & Serre 2014 (ICLR) | complex units: magnitude = rate, phase = timing; synchrony gates and binds | simple synthetic shape and bar stimuli (from ancillary files **[unconfirmed details]**) | Qualitative demo for perceptual grouping |
| Löwe et al. 2022, Complex AutoEncoder (TMLR) | magnitude = feature present; **relative phase differences** say which features bind | simple multi-object datasets; later described as grayscale, up to 3 shapes | Yes, for unsupervised object discovery; limited by its 1-D phase space |
| Stanić et al. 2023 (NeurIPS) | complex AE plus contrastive objective | multi-object **colour** datasets, more than 3 objects; argues earlier synchrony models handled fewer than 3 | Yes, for object discovery; frames phase binding as an alternative to slots |
| Löwe et al. 2023, Rotating Features (NeurIPS oral) | n-D vectors: magnitude = presence, **orientation = object identity**; similar orientations processed together | 4Shapes (n = 2 fails, n = 6 separates all 4), 10Shapes (n = 10, ARI-BG 0.959), Pascal VOC, FoodSeg103 | Yes, and shows **orientation dimension limits how many groups can be separated** |
| Miyato et al. 2025, AKOrN (ICLR oral) | generalized Kuramoto units on hyperspheres; synchronisation binds; readout uses norms for global-phase invariance | object discovery (Tetrominoes, dSprites, CLEVR, Shapes, CLEVRTex, Pascal VOC, COCO), Sudoku, CIFAR-10 robustness and calibration | Yes, for grouping; Sudoku is constraint satisfaction, not key-value binding |

What this literature supports: relative phase or orientation as a **grouping (segmentation) code**, with a common-rotation-invariant readout. AKOrN's norm readout and the CAE magnitude/phase split are the precedents for rev13's Q_ij. What it does **not** show: phase as the mechanism for *sequential, role-filler, key-value* binding of the kind `tasks.binding` needs. Rotating Features also suggests that a single complex number per unit (n = 2) is a weak grouping code once there are more than about 3 groups. That bears directly on P = 4.

## 3. Neuroscience status of binding by synchrony (balanced)

- **For:** Singer (1999, *Neuron* 24:49–65) argues synchrony is a versatile code for defining relations among distributed, coarse-coded neurons and resolves the superposition problem. Gray (1999, *Neuron* 24:31–47, same issue) defends the temporal-correlation hypothesis **[not read; cited from search snippet]**. Martin & von der Heydt (2015, *J Neurosci* 35:6860–6870) find synchrony between border-ownership neurons coding the same object, including for unattended objects, and higher synchrony with faster responses. They interpret it as a signature of grouping circuits, and note the binding-related synchrony is weak relative to random fluctuations.
- **Against:** Shadlen & Movshon (1999, *Neuron* 24:67–77): the hypothesis is "a theory only of how binding is signaled", not of how it is computed, and the evidence is largely indirect. Roelfsema, Lamme & Spekreijse (2004, *Nat Neurosci* 7:982–991): in monkey V1 during contour grouping, synchrony was unrelated to grouping, while rate covariation tracked attention. Thiele & Stoner (2003, *Nature*): synchrony in MT does not track motion coherence **[cited via secondary source; not read]**. Roelfsema (2023, *Neuron* 111:1003–1019): binding is carried by **firing-rate enhancement** (object-based attention labelling), and "they don't need to oscillate or synchronize".
- **Balance:** the computational question is open. The empirical case for synchrony *as the binding code* is weak to negative in the best-controlled primate studies. Synchrony may reflect grouping circuitry rather than carry the code. So rev13 should treat phase binding as an engineering hypothesis to test, not as something borrowed from neuroscience. This matches rev13's own naming policy.

## 4. Holographic and vector-symbolic binding

- **HRR** (Plate 1995, *IEEE TNN* 6:623–641): bind by circular convolution, which keeps the dimension fixed. Unbind approximately with circular correlation, then clean up with an item memory.
- **FHRR** (Plate 1994/2003, per the Kleyko et al. survey): components are unit phasors e^{iθ}. **Bind = elementwise complex multiplication** (phases add), unbind = multiply by the conjugate, bundle = addition. Binding preserves unit modulus.
- **Kanerva 2009** (*Cogn Comput* 1:139–159): the hyperdimensional-computing framing, with random high-dimensional codes that are near-orthogonal.
- **Frady, Kleyko & Sommer 2018** (*Neural Comput* 30:1449–1513): recurrent networks as VSA sequence indexers, with a capacity theory for superposed storage in RNN states. This is the closest theory for "how much a recurrent complex state can hold".
- **Frady & Sommer 2019** (*PNAS* 116:18050–18059): threshold phasor associative memory, a Hopfield-like attractor network in complex state space with a Lyapunov function and high capacity. It maps phase to spike timing.
- **Resonator networks** (Frady, Kent, Olshausen & Sommer 2020, *Neural Comput* 32:2311–2331; Kent et al. companion 32:2332–2388): recurrent factorisation of bound products by alternating unbinding and clean-up.

**Fit to rev13.** A complex-state substrate can carry an FHRR memory natively: m = Σ_p k_p ⊙ v_p, where k and v are phasor codes injected through B. Retrieval is m ⊙ conj(k_q). The matched term returns v_q, and the other P−1 terms add crosstalk of variance about (P−1)/D per component for D-dimensional random codes. Clean-up over 8 values then succeeds when D is large relative to P (my derivation of the standard VSA crosstalk argument **[approximate]**). Two consequences:

1. **Q_ij = z_i conj(z_j) is not the VSA unbinding.** It compares units *within* the state and is query-independent except through the last dynamics step. The principled relational readout for retrieval is **query-conditioned**: r = z ⊙ conj(c(kq)), relative orientation *between state and query code*. Rev13 should add it as a readout arm ("Hk") beside Hq.
2. **It gives an analytic reference curve.** Ideal FHRR accuracy as a function of (P, D) is the "capacity ceiling" a geometric model of state size D can be compared against.

## 5. Recommended graded binding task and capacity scaling

**Task `binding_graded` (new function in `tasks_geo.py`; leave `tasks.py` alone for the smoke code hash):**

- Keys: P distinct of 8. **Values: P distinct of 8, drawn without replacement.** That makes the key-blind ceiling exactly 1/P with no histogram shortcut.
- P ∈ {1, 2, 3, 4}, extended to 6 if P = 4 is solved. Optional delay D ∈ {0, 10} blanks before QUERY.
- **Swap twin (main metric):** for each eval sequence, build a twin with the values of two pairs swapped (same bag of keys and values) and query one of the swapped keys. **Pair-correct** = correct on both twins. A key-blind model gives the same answer on both twins, so it scores 0 by construction. Also report the normalised binding score b = (acc − 1/P)/(1 − 1/P).
- Optional MQAR-style multi-query arm (query all P keys) for denser gradient.

**Capacity and fairness:**

- Grid P × state size S, where S = state reals ∈ {16, 32, 64, 128}: complex units 8–64, and GRU/IRNN/ORNN hidden or LRU state matched in reals. Report parameters alongside. Match on **state reals** as the primary axis and on parameters as the secondary axis. Today's smoke matching gives the oscillators 96 state reals against about 39 for the GRU, unreported.
- Training: at least 20k steps with time-to-threshold logged, a per-model LR sweep {1e-3, 3e-3, 1e-2} chosen on held-out data, and 5 seeds. The same budget applies to every model, and a P curriculum is allowed only if applied to all.
- Output: per model, the critical state size S*(P) where pair-correct ≥ 0.9, plus the analytic FHRR curve as reference.

**What would support "relative orientation carries relational information":**

1. A geometric model reaches pair-correct ≥ 0.8 at P = 4 with S*(P) no worse than the best conventional model at matched state reals.
2. **Relative-rotation θ-sweep:** after the pairs and before the query, rotate the whole state by a common θ **without** rotating subsequent inputs. If retrieval uses the relative orientation between stored content and the injected query code, b falls roughly as cos θ: intact at 0, key-blind at π/2, and systematically wrong at π if the readout is linear in the unbinding. Rotating the state **and** B by θ must leave b unchanged. Equivariant dynamics guarantee that result, so it is a sanity check, not evidence. A raw-coordinate GRU has no comparable operation. Run the same sweep on LRU as the conventional complex control.
3. **Dissociation:** an independent per-unit phase scramble drops b to ≤ 0.1, while an amplitude scramble in [0.5, 1.5] drops b ≤ 0.05.
4. Hq or Hk ≥ the coordinate readout on pair-correct at matched S.

Criteria 2 and 3 have to be measured on b or pair-correct, never on raw accuracy. On the current task, raw accuracy mostly measures the value histogram.

---

## What this means for rev13 H3 and the binding task

- **The smoke binding results carry no information about binding**, for or against oscillators. All models reached only the key-blind ceiling. The binding phase-scramble column (0.34–0.38) shows that per-unit phase scrambling partly destroys the stored *value histogram*. It does not show that phase carries *relations*.
- **H3 as written is half tautological.** "Hq is invariant to global rotation while coordinate readouts are not" holds by construction of the readout, as rev13 §3 already says. With equivariant dynamics (complex-linear C, |z|²z, iω) it also holds for the trajectory when inputs rotate too. Preregistered T4 (on recall60) therefore tests an identity, not a hypothesis. The informative H3 evidence is §5 criteria 1–4.
- **binding2 and binding4 in the geometry preregistration** have key-blind ceilings of 0.5625 and 0.4121. Results at or near those values must be reported as "no binding". The preregistration is frozen, so add this to the report's interpretation rather than editing the preregistration.
- **Expected outcome at current budgets:** probably another tie at the ceiling. Escaping it needs longer training, larger state, or a multiplicative readout (gating, Hk). The GRU has gating, which is why it is the control to beat.
- The phase-binding literature (CAE, Rotating Features, AKOrN) motivates relative orientation as a *grouping* code. Rotating Features' n = 2 limit (about 3 groups) warns that one complex number per unit may be too narrow for P ≥ 4. Rev13 §2's generalisation to ℝ^d with a group action is the relevant escape hatch.

## Corrections to apply

These are listed only; no file other than this one was edited. Status 2026-12-09: items 1–4 have since been applied to the smoke report (by the caller), and item 6 is covered by rev13.1 §9.

1. **`docs/current/UCA-Rev12-Smoke-Report.md`, "What it tells us", bullet 1:** replace "The binding plateau sits above 'guess one of the four shown values' (0.25), so the models learned partial structure." with: "The binding plateau (0.397–0.416) equals the key-blind Bayes ceiling: guessing the most frequent shown value scores 0.412, because values are drawn with replacement; a random shown slot scores 0.344. No model shows evidence of binding keys to values."
2. **Same file, accuracy table header:** change "chance 0.125" to "chance 0.125; binding key-blind ceiling 0.412".
3. **Same file, phase-scramble bullet:** add: "On binding, the scrambled scores (0.34–0.38) sit between the random-slot (0.344) and key-blind (0.412) levels: the scramble damages the stored value histogram, not a binding."
4. **Same file, "No oscillatory advantage" bullet:** add: "Model B is linear time-invariant with a linear readout, so it can only compute additive (counting) rules; its tie with the GRU shows that no model went beyond the additive regime in 1,500 steps × 64."
5. **`uca-tests/unified-computational-architecture-rev13.md` §4, H3 row:** replace the evidence with: "On `binding_graded`, a geometric model reaches pair-correct ≥ 0.8 at P = 4 with S*(P) ≤ the best conventional model at matched state reals; binding score b falls with relative rotation θ of state against the incoming query (≈ cos θ), is unchanged when state and input are rotated together, and drops to ≤ 0.1 under independent phase scramble but ≤ 0.05 under amplitude scramble. Global-rotation invariance of Hq is a property of the readout and is not counted as evidence."
6. **rev13 §3:** ~~add a query-conditioned readout Hk~~ **done in rev13.1 §9 (unbind-readout)**. Remaining change: cross-reference §9 from §3, and add a matched-prior conventional control (a bigram-input GRU or a multiplicatively gated GRU) to `preregistration_geo2`'s successor so that C2 compares substrates rather than priors.
7. **rev13 §5:** replace "graded binding with a drop rule" with "graded binding (`binding_graded`: distinct values, P ∈ {1..4}, swap-twin pair-correct, key-blind floor 1/P), P × state-reals grid {16, 32, 64, 128}, ≥ 20k steps, per-model LR sweep, 5 seeds; FHRR analytic capacity curve as reference". Add "matched state reals" beside matched parameters in the matching rule.
8. **`osc/osc/tasks_geo.py` (future change, not made):** add `binding_graded(n, pairs, g, twin=False)` with values drawn without replacement (`torch.randperm(8)[:pairs]`) and a twin generator that swaps two pairs' values. Add the θ-sweep intervention (`rotate_state_only`, `rotate_state_and_input`) to the models. Keep `tasks.py` unchanged.
9. **Geometry report (`UCA-Rev13-Geometry-Report.md`) and rev13 §8:** rev13 §8 already states the key-blind plateau. Replace the simulated values with the exact ones (0.5625 and 0.4121), and add that T4's pass is a readout identity, not evidence about the dynamics.
10. **Rev13.1 confirmation report:** report binding4 against the 0.4121 key-blind floor, and add the θ-sweep and swap-twin probes as secondary analyses (non-gating, since `preregistration_geo2` is frozen).

## References

- Ba, Hinton, Mnih, Leibo, Ionescu (2016). Using Fast Weights to Attend to the Recent Past. arXiv:1610.06258 (NeurIPS 2016, venue **[unconfirmed on page]**). https://arxiv.org/abs/1610.06258. Task §4.1 and Table 1 read from the PDF.
- Fu, Dao, Saab, Thomas, Rudra, Ré (2023). Hungry Hungry Hippos: Towards Language Modeling with State Space Models. ICLR 2023. https://arxiv.org/abs/2212.14052. Table 2 and §3.2 read from the PDF.
- Arora, Eyuboglu, Timalsina, Johnson, Poli, Zou, Rudra, Ré (2023). Zoology: Measuring and Improving Recall in Efficient Language Models. arXiv:2312.04927 (ICLR 2024 **[unconfirmed]**). https://arxiv.org/abs/2312.04927. Definition 3.1, §4.3, Fig. 6 and App. H.6 read from the PDF.
- Schlag, Irie, Schmidhuber (2021). Linear Transformers Are Secretly Fast Weight Programmers. ICML 2021 (PMLR 139). https://arxiv.org/abs/2102.11174. §4.1 and §6.1.1 read from the PDF.
- Reichert, Serre (2014). Neuronal Synchrony in Complex-Valued Deep Networks. ICLR 2014. https://arxiv.org/abs/1312.6115
- Löwe, Lippe, Rudolph, Welling (2022). Complex-Valued Autoencoders for Object Discovery. TMLR. https://arxiv.org/abs/2204.02075
- Löwe, Lippe, Locatello, Welling (2023). Rotating Features for Object Discovery. NeurIPS 2023 (oral). https://arxiv.org/abs/2306.00600
- Miyato, Löwe, Geiger, Welling (2025). Artificial Kuramoto Oscillatory Neurons. ICLR 2025 (oral). https://arxiv.org/abs/2410.13821
- Stanić, Gopalakrishnan, Irie, Schmidhuber (2023). Contrastive Training of Complex-Valued Autoencoders for Object Discovery. NeurIPS 2023. https://arxiv.org/abs/2305.15001
- Singer (1999). Neuronal Synchrony: A Versatile Code for the Definition of Relations? *Neuron* 24:49–65. https://doi.org/10.1016/S0896-6273(00)80821-1
- Shadlen, Movshon (1999). Synchrony Unbound: A Critical Evaluation of the Temporal Binding Hypothesis. *Neuron* 24:67–77. https://www.cns.nyu.edu/~tony/Publications/shadlen-movshon-1999.pdf
- Gray (1999). The temporal correlation hypothesis of visual feature integration: still alive and well. *Neuron* 24:31–47. **[not read]**
- Roelfsema, Lamme, Spekreijse (2004). Synchrony and covariation of firing rates in the primary visual cortex during contour grouping. *Nat Neurosci* 7:982–991. https://www.nature.com/articles/nn1304
- Thiele, Stoner (2003). Neuronal synchrony does not correlate with motion coherence in cortical area MT. *Nature*. **[not read; URL not verified]**
- Martin, von der Heydt (2015). Spike Synchrony Reveals Emergence of Proto-Objects in Visual Cortex. *J Neurosci* 35:6860–6870. https://pmc.ncbi.nlm.nih.gov/articles/PMC4412900
- Roelfsema (2023). Solving the binding problem: Assemblies form when neurons enhance their firing rate—they don't need to oscillate or synchronize. *Neuron* 111:1003–1019. https://doi.org/10.1016/j.neuron.2023.03.016
- Plate (1995). Holographic Reduced Representations. *IEEE Trans Neural Netw* 6:623–641. https://redwood.berkeley.edu/wp-content/uploads/2020/08/Plate-HRR-IEEE-TransNN.pdf
- Kanerva (2009). Hyperdimensional Computing: An Introduction to Computing in Distributed Representation with High-Dimensional Random Vectors. *Cogn Comput* 1:139–159. https://link.springer.com/article/10.1007/s12559-009-9009-8
- Kleyko, Rachkovskij, Osipov, Rahimi (2022). A Survey on Hyperdimensional Computing aka Vector Symbolic Architectures, Part I (FHRR section; author list **[unconfirmed]**). https://arxiv.org/abs/2111.06077
- Generalized Holographic Reduced Representations (2024; FHRR operations as unit-phasor elementwise multiplication). https://arxiv.org/abs/2405.09689
- Frady, Kleyko, Sommer (2018). A Theory of Sequence Indexing and Working Memory in Recurrent Neural Networks. *Neural Comput* 30:1449–1513. https://arxiv.org/abs/1803.00412
- Frady, Sommer (2019). Robust computation with rhythmic spike patterns. *PNAS* 116:18050–18059. https://arxiv.org/abs/1901.07718
- Frady, Kent, Olshausen, Sommer (2020). Resonator Networks, 1. *Neural Comput* 32:2311–2331. https://arxiv.org/abs/2007.03748. Companion: Kent, Frady, Sommer, Olshausen, *Neural Comput* 32:2332–2388. https://arxiv.org/abs/1906.11684
