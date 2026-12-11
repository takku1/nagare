# Nagare open problems: what a Transformer does, and the Nagare way to do it

**Date:** 2026-12-11. **Status:** research agenda, development only. Every proposal below is a hypothesis with a stated test; nothing here is a result unless marked [DEV] with the run that produced it. Theory: `Nagare-RDM-Theory.md` §4.0 (derivations D1–D7). Report: `Nagare-Core-Report.md`.

**The rule for this list.** Nagare does not borrow a Transformer part and bolt it on. Each capability must come out of the one medium (activity $z$, fast synapses $S$ on a sparse graph, the now-key, local plasticity), with a derivation of why the medium can do it, a prediction stated before the run, and a source in neuroscience or ML that the mechanism stands on. Where the brain solves the same problem under the same constraint (fixed synaptic state, local learning), that solution is the first candidate.

## The map

| Transformer mechanism | What it buys | Nagare equivalent now | Status [DEV] | The Nagare way (proposal) |
|---|---|---|---|---|
| KV cache | every past token individually retrievable | fast synapses $S$, input-keyed (N5k) | 8 pairs 0.999; 32 pairs 0.90 token / 0.02 sequence (Transformer 1.00) | **sparse keys (D7, N7) + RLS writes (D8, N8), factorial running**; expected-load heuristic $P\lesssim N/a$ with an interior optimum $a^*$ |
| Attention | content-based selection | input-keyed retrieval + learned gate | MQAR solved at 8 pairs | sparse-key retrieval; separate query and key codes (Q2) |
| Multi-head attention | several retrieval views at once | none distinct | not established | **several sparse codes on disjoint unit groups** (P3) |
| Positional encoding | order and distance | history in $z$; retention $\lambda$ | partial | **drifting temporal context** (P4) |
| Residual connections | carry information through steps | $a\odot z$ and retention | partial | already the leak term; test depth of carry (P5) |
| Feedforward network | nonlinear feature transform | $\tanh$ recurrent dynamics | present | internal settling steps (P9) |
| Normalization | numerical stability, gain control | NLMS-normalized writes | partial | **divisive normalization of activity** (P6) |
| Working memory | hold the current item | now-key, sample-and-hold gate | present (selection 1.00, release 1.00 / 0.00) | keep; remove the training teacher (P10) |
| Adaptive forgetting | control retention | input-gated $\eta$, $\lambda$ (dyn) | present; matters at high load | split write vs retention (running: N5ke, N5kl) |
| Hierarchical abstraction | compose features into higher ones | none measured | not established | **multiple timescales across units** (P7) |
| Mixture of experts | specialized computation | none | missing | **locally regulated plasticity** (P8) |
| Adaptive computation | more steps for harder inputs | fixed one step per token (+1 think step) | not established | **settling with a learned halt** (P9) |
| Long-term learning | knowledge across episodes | slow $W$, trained offline | offline only | **replay consolidation $S\to W$** (P11) |

## The problems, in priority order

### P1. Recall capacity at fixed state (the "KV cache" problem) — top priority

**Measured [DEV, seed 100].** MQAR with 32 pairs, length 256, vocabulary 1,024: Transformer 1.00 token / 0.99 sequence; N5k 0.90 / 0.02; key-only N1k 0.11; 2-layer Gated DeltaNet 0.002. At 8 pairs N5k is 0.999. A Transformer's cache grows with the context; Nagare's state is fixed (1,280 reals at $N=128$), so it must compress.

**Why it fails (D6).** Each fast row stores a linear map from its $k$ local key coordinates, so it holds at most $k$ transitions exactly; at $k=8$ and $P=32$ about 75% of each row's targets are unexplained. Every transition is written, including the useless value→next-key ones, so the load is closer to $2P$.

**The Nagare way (D7).** Recode the key sparsely before it touches the store, as the dentate gyrus does before CA3 (about 2% active) and the fly mushroom body does after a ~40× expansion (about 5% active). With the $a$ largest coordinates kept, a row is engaged with probability $ak/N$, so the expected row load becomes about $Pak/N$ and the heuristic condition $P\lesssim N/a$. This is not a guarantee (exact coverage $1-\binom{N-k}{a}/\binom{N}{a}$, overflow from load variance, and fewer rows to rebuild the value as $a$ falls), so the prediction is an optimum $a^*$, not monotone gains (theory D7, corrected). The state stays fixed. This is the classical result that sparse patterns raise associative capacity, roughly as $1/(f\ln(1/f))$ for activity fraction $f$ (Tsodyks & Feigel'man 1988; asymptotics in arXiv 2112.06711). It is also what bounds every fixed-state model: recall is limited by state size (Arora et al. 2024), so the goal is the best recall per state real, not an unbounded cache.

**Tests (running).** N7 ($a=4$), N7a2, N7a8 on 32 pairs; N7 on 8 pairs and on the joint task. Predictions S1–S5 are in theory D7. Running alongside: the degree sweep $(N,k)$ at equal $Nk$ and at fixed $N$ (D6 P1–P2), and the write-rate vs retention split (D6 P3). **Next if D7 holds:** a capacity curve over $P\in\{8,16,32,64,128\}$ for N7 vs Transformer vs Gated DeltaNet at matched state, reporting recall per state real.

### P2. Selection by content, not by the exact token

**Gap.** The input key retrieves by the identical token. Attention retrieves by learned similarity: a query can differ from the stored key.

**The Nagare way.** Let the query code be a learned sparse code of the current drive, and the write key the same map of the previous drive, so retrieval is by code overlap. Sparse random projections preserve neighbourhoods (the fly's similarity search is a locality-sensitive hash; Dasgupta, Stevens & Navlakha 2017), so similar tokens retrieve similar memories without a separate attention module. **Test:** MQAR where queries are noisy or paraphrased keys (a held-out key→query map); compare the exact input key against the sparse code.

### P3. Several retrieval views at once (multi-head)

**The Nagare way.** Partition the units into $h$ groups, each with its own sparse key code over its own neighbourhoods: $h$ "dentate projections" into one store. No new state, $h$ independent addressings. **Test:** tasks that need two lookups per step (two-hop MQAR, key→value→value); $h\in\{1,2,4\}$ at equal state.

### P4. Order and distance (positional encoding)

**The Nagare way.** A slowly drifting context vector bound into each write, so that retrieval carries "when" as well as "what". This is the temporal context model of human free recall: context drifts gradually and is retrieved with the item, which gives recency and contiguity (Howard & Kahana 2002). In the medium, a subset of units with retention near 1 and input-driven drift plays that role. **Test:** "which came first" and "what came after X" probes; position-recall at lengths beyond training.

### P5. Carrying information through many steps (residual)

**Status.** The leak $a\odot z$ and the now-key carry the held item (D64 selection 1.00). **Test:** delay curves to $D=256$ and 1,024 for the joint task; failure there would call for an explicit slow-unit pool (P7).

### P6. Gain control (normalization)

**The Nagare way.** Divisive normalization of activity, each unit divided by the pooled activity of its neighbourhood, the computation found across neural systems (Carandini & Heeger 2012). It is local, uses the existing graph, and would stabilize the activity as $N$ and the degree grow (the degree sweep may show instability). **Test:** add it to N5k; compare stability and recall across the degree sweep.

### P7. Hierarchy through timescales

**The Nagare way.** Units with a spread of retention and leak timescales, so fast units track tokens and slow units integrate structure; the multiscale framework (archived `Multiscale Recurrent Neural Dynamics.md`) and the brain's timescale hierarchy point here. Earlier uniform slowness failed (RDM-01: holding 0.54, binding destroyed), so the test is a *spread*, not slowing everything. **Test:** S3 with nested structure, length extrapolation, and a probe of which units carry which level.

### P8. Specialization without modules (mixture of experts)

**The Nagare way.** Local regulation of plasticity: each row's write rate and retention computed from local signals (its activity, its error, its neighbourhood) by one shared rule, so different regions of the medium can come to specialize without predefined experts. This is the neuromodulated-plasticity line (Miconi et al., Backpropamine, 2019). **Test:** after training on mixed tasks, does the per-row gate differ by task family, and does ablating a region hurt one family selectively?

### P9. Spending more computation on harder inputs

**The Nagare way.** Let the medium settle for several internal steps per token with no new input, stopping by a learned halting signal from the activity (Adaptive Computation Time; Graves 2016). The core already supports extra "think" steps. Risk: ordinary plasticity during internal steps writes junk, so writes are gated off during settling (a control arm keeps them on). **Test:** S5/A5 under a curriculum, where one step per token is not enough; steps used vs difficulty.

### P10. Regulation without a teacher

**Measured [DEV].** Without the training teacher, selection and release hold (1.00, 0.00 stale) but held-out composition falls from 0.95–1.00 to 0.41–0.68 (N5). **The Nagare way.** A local, label-free signal for when to write the now-key: surprise at the operator token, or the prediction error the medium already computes. **Test:** `noteach` with the error-driven gate; target composition ≥ 0.90 with no teacher.

### P11. Learning across episodes (consolidation)

**The Nagare way.** Complementary learning systems: fast synapses $S$ learn within an episode, slow weights $W$ learn across episodes by replaying what $S$ held, interleaved so old knowledge is not overwritten (McClelland, McNaughton & O'Reilly 1995). **Test:** a stream of episodes sharing a hidden rule; does replay $S\to W$ make later episodes faster without forgetting earlier ones?

### P12. Endogenous addressing (the medium asks its own questions)

**Gap.** Settling (P9) only continues current activity; nothing yet lets the medium *generate* a retrieval request. **The Nagare way.** One addressing law for external and internal queries, $q_t=\mathrm{Sparse}_a(B_d d_t+B_z z_t+B_h h_t)$, read $r=S\,q_t$: with $d_t=0$ the query comes from activity and the held item alone. **Test:** traversal of randomized association graphs, start cued externally, unseen paths, no intermediate tokens; compare with plain settling at equal compute; intervene on $q$ and $S$ to show the path runs through them; block repeated writes from fabricating memory. (Proposal D of `nagare-research-directions.md`.)

**First screen [DEV, 2026-12-11, `Nagare-Recursive-Geometry-Findings.md`]:** shared-store feedback $q=d+\gamma\tanh((A\odot S)d)$ on the actual medium. The mechanism is real (the addressing term is about 25% of the direct memory term per write, exact decomposition), but acquisition did not improve (phase-2 MSE 0.2428 at $\gamma=0.5$ vs 0.2370 external queries; every seed favoured external), and $\gamma\ge0.5$ damages trained N5k checkpoints (composition 0.98 → 0.78). **Not adopted into the core.** Why the screen cannot decide: the base medium is far from fitting the task (G0 0.237 vs a sliding-window regression 0.079, target energy 0.306) after 75 updates per policy, so an addressing effect has little room to show. A D6 reading also predicts harm: the feedback reads from the same store that is already over its per-row load, so it adds the store's interference to the address. **Next, only after the capacity batch:** the findings' own proposal (separately trained G0 vs G3 to a fit threshold, anchored vs recursive write addresses), run on a task the base medium fits, and with the query read from a less loaded store (sparse or RLS) as a factor.

### P13. Interference-aware metaplasticity

Sparse keys make conflicting writes rarer; covariance-aware writes make them less damaging. Built as N8 (per-row RLS, theory D8) in a 2×2 factorial with N7, running. Equal-memory control required; diagonal approximation next if full RLS wins. Option from the same proposal: project ordinary writes off the now-key direction (earlier projection arms failed, so diagnostic only).

### P14. Structural plasticity

Under a fixed edge budget, move edges toward rows with persistent unmet demand (high residual, saturated load): $A_{t+1}=\mathcal G(A_t,S_t,z_t)$. Deferred until N7/N8 show whether a better code solves capacity cheaply. Controls: random rewiring at the same rate and a static larger graph; a growing graph counts as growing memory.

## Notes from the external reviews (2026-12-11), adopted

- **Sparse values to match sparse keys (N7 extension):** store a locally recoverable code $m(q)\odot E_\theta(v,q)$ on the rows the key reaches and let the recurrence rebuild the value; risk: different keys for the same value must rebuild the same content.
- P2 should also test semantically equivalent cues that are geometrically different. P3's hand partition is an engineered baseline, not emergent specialization. P4: repeated items in different contexts. P5: a leak is not a residual; test gradient carry as well as retention. P7: timescales need causal evidence of abstraction levels. P10: surprise is not relevance; predictable but important content must still be kept. P11: the replay generator is unspecified.
- **Four properties.** Activity (what is happening), plasticity (what experience changes), geometry (what can interact), regulation (what may change). The working question is whether these four suffice for P1–P14, rather than adding a module per problem.
- The alternate concept `nagare-research-directions.md` maps onto this list: A → P13, B → P1/P2, C → P11/P14, D → P12/P3, E → P6/P7/P8, F → P9/P10/P4. Its experimental order (freeze N5k confirmation; capacity grid with pair count, vocabulary and delay varied separately; report per-write damage and the address Gram spectrum) is adopted.

## What is not on this list

Beating a Transformer on recall is a means, not the goal. The goal remains a single plastic medium in which memory, context and computation coexist and reusable functional organization develops. A Nagare result counts when it comes with the causal probe that shows where in the medium the capability lives (as the transplant-by-carrier result does for the reusable intermediate).

## Sources

- Tsodyks, M. & Feigel'man, M. (1988). The enhanced storage capacity in neural networks with low activity level. *Europhysics Letters*. [scilit record](https://scilit.net/publications/d18e0764f9ba1cfdc0aa9e7b9458d7ab); sparse-capacity asymptotics $1/(f\ln(1/f))$: ["Storage capacity of networks with discrete synapses and sparsely encoded memories", arXiv 2112.06711](https://arxiv.org/pdf/2112.06711); review: [Knoblauch et al. 2010](https://redwood.berkeley.edu/wp-content/uploads/2018/01/knoblauch2010memory.pdf).
- Dasgupta, S., Stevens, C. & Navlakha, S. (2017). A neural algorithm for a fundamental computing problem. *Science* 358:793–796. [PDF](https://www.its.caltech.edu/~jkenny/nb250c/papers/Dasgupta-2017.pdf). About 50 inputs expand to about 2,000 Kenyon cells, the top 5% kept.
- Arora, S. et al. (2024). Simple linear attention language models balance the recall-throughput tradeoff. ICML. [arXiv 2402.18668](https://arxiv.org/abs/2402.18668). Recall is bounded by recurrent state size; attention's KV cache grows with length.
- Howard, M. W. & Kahana, M. J. (2002). A distributed representation of temporal context. *J. Math. Psychol.* [PDF](https://people.bu.edu/marc777/docs/HowardKahana02-JMP.pdf).
- Carandini, M. & Heeger, D. J. (2012). Normalization as a canonical neural computation. *Nat. Rev. Neurosci.* 13:51–62. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC3273486).
- Graves, A. (2016). Adaptive computation time for recurrent neural networks. [arXiv 1603.08983](https://arxiv.org/abs/1603.08983).
- Kanerva, P. (1988). *Sparse Distributed Memory*. MIT Press. Related models: [Kanerva 1993](https://redwood.berkeley.edu/wp-content/uploads/2020/08/KanervaP_SDMrelated_models1993.pdf).
- McClelland, J., McNaughton, B. & O'Reilly, R. (1995). Why there are complementary learning systems in the hippocampus and neocortex. *Psychological Review*. (Also in `brain/01-neuroscience/09-hippocampus-and-memory.md`.)
- Miconi, T. et al. (2019). Backpropamine: training self-modifying neural networks with differentiable neuromodulated plasticity. ICLR.
- Hippocampal circuit roles (DG pattern separation ~2% active; CA3 pattern completion, Marr 1971, Treves & Rolls 1994): `brain/01-neuroscience/09-hippocampus-and-memory.md`. Mushroom-body sparse coding (~5% active, ~40× expansion): `brain/comparative-cognition/laws.md`.
