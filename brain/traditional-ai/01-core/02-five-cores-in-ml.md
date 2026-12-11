# The five cores, in ML terms

Each core of `../../UNDERLYING-ANALYSIS.md` §3: its statement, what mainstream ML already shows, and what it leaves open.

## Core 1: the hold–update dilemma needs a gate

**Statement.** A linear time-invariant memory cannot both hold through long distraction and update quickly (corrected bound: minimum update time ≈ 17 / 48 / 147 / 472 steps for D = 16 / 64 / 256 / 1024, ≈ D^0.8). Input-dependent dynamics, a gate, solve both.

**ML evidence.**
- The LSTM's forget gate (1997) is the original fix to vanishing gradients, which is the training-time face of the same dilemma [K].
- Mamba (2023) motivates selectivity with exactly this result: LTI S4 fails selective copying and induction-head tasks; input-dependent Δ solves them [K].
- Every strong linear-recurrent model since adds data-dependent decay: Griffin's RG-LRU, xLSTM, Gated DeltaNet's α, FoX's forget gate in softmax attention [K/V].
- Barrier control (Kramers) has an ML analogue in gate saturation: a sigmoid gate pinned near 1 holds, but its gradient vanishes, so it is slow to learn to release. Practitioners initialise forget-gate biases high (Jozefowicz et al. 2015) [K], a chosen "deep well".

**Open in ML.** Gates are learned implicitly from the LM loss. Nobody reports them as hold/release decisions or measures their failure directions. The brain/ regime map (`../03-architecture/03-regimes-as-hyperparameters.md`) would make them first-class.

## Core 2: interference and capacity, solved by compression

**Statement.** N items superposed in d dimensions, cleaned up against M candidates, need N ≲ d / 2ln(M/ε). Matrices scale as d², vectors as d. Compression (chunking, MDL grouping) raises effective capacity.

**ML evidence.**
- Superposition (Elhage et al. 2022) [K]: networks pack more sparse features than dimensions, with interference that grows with feature density.
- Linear attention can store at most d_key orthogonal key–value pairs before crosstalk (Schlag et al. 2021) [K]; DeltaNet's error-correcting write was introduced for exactly this reason.
- MQAR (Arora et al. 2023) [K]: recall tracks recurrent state size.
- Compression is everywhere: BPE tokenization is greedy MDL chunking of text; KV-cache merging and quantisation; summarisation memories in agents; slot attention groups pixels into objects (Locatello et al. 2020) [K].

**Open in ML.** Capacity is rarely counted *in chunks*. Does a model's long-context recall scale with the number of meaningful groups rather than tokens (GB4)? Cheap to test, rarely tested.

## Core 3: selection by value, not by surprise

**Statement.** Hold item c if its value of holding, VoH(c) = p_use · [ΔV − min(retrieve, re-sample cost)] − κ·E[time to use], beats the weakest held item. Release by Belady (furthest next use). Surprise is the right signal for *writing storage*, the wrong one for *holding*.

**ML evidence.**
- KV eviction moved from salience proxies (H2O's cumulative attention) to **learned future usefulness** in 2025–26: TRIM-KV distils retention scores from a frozen model; KV Policy trains per-head RL rankers; ForesightKV frames it as an MDP [V]. TRIM-KV explicitly argues past attention is a poor proxy for future importance [V]. That is P2 in systems language.
- **Titans** gates *memory writes* by gradient surprise and skips predictable tokens [V]. This matches the brain/ split: surprise is for storage. It also predicts Titans' known weak spot: a predictable item that must be *held* gets no write. [CONJ, testable with retro-cue G4]
- Active learning and exploration bonuses use expected information gain, the epistemic half of active inference's expected free energy [K].
- Belady's MIN is the standard offline optimum in caching; learned cache replacement ("Parrot", Liu et al. 2020) [K] imitates it.

**Open in ML.** Learning p_use without labels is still the hard part (`../../UNDERLYING-ANALYSIS.md` §8). The KV-eviction work suggests one answer: **distil p_use from where a teacher model's future attention actually goes**. That is a self-supervised VoH target (`../03-architecture/02-training-recipe.md`).

## Core 4: noisy readout, signal detection, accumulation

**Statement.** Optimal readout accumulates log-likelihood ratio to a bound (SPRT/DDM). Discrimination is d′, bias c, confidence a monotone function of log odds; metacognition is meta-d′/d′.

**ML evidence.**
- Logits are log odds by construction; softmax confidence is the Peirce–Jastrow form when calibrated [K].
- Adaptive computation (ACT, PonderNet, early exit) halts when a confidence bound is crossed [K]. Reasoning models' "thinking time" and self-consistency voting are accumulation across steps or samples [K].
- Calibration: Kadavath et al. 2022 [K]. Meta-d′ for LLMs: 2025–26 preprints [V], which also show temperature moves the criterion, not sensitivity.

**Open in ML.** Few papers report d′ and criterion separately, so "hallucination" mixes low sensitivity with a liberal criterion. PSY-R would split them.

## Core 5: the present is a window

**Statement.** Retention (smooth the last l steps) + impression + protention (predict the next k), log-compressed in time. Commit at the edge of the revision window.

**ML evidence.**
- Retention: sliding-window attention, ALiBi, FoX decay, HiPPO's scale-invariant history projection [K/V].
- Protention: next-token prediction is the training objective; multi-token prediction heads and speculative-decoding drafts extend it k steps ahead [K].
- Revision then commit: **wait-k** simultaneous translation (Ma et al. 2019) [K] reads k tokens ahead before committing each output, and streaming ASR uses right-context lookahead. Bidirectional and diffusion LMs revise freely before committing.
- Log time: multi-timescale SSM initialisations spread decay rates geometrically (S4D, LRU) [K], which is the spectrum-of-rates Laplace memory.

**Open in ML.** Autoregressive LLMs commit every token at once (l = 0). Whether a short revision window before latching into slots helps holding is untested (PH5).

## Summary table

| Core | ML has it? | Where | What brain/ adds |
|---|---|---|---|
| 1 gate | yes | LSTM, Mamba, GDN, FoX | gates as named hold/release decisions with two failure directions |
| 2 capacity | yes | superposition, MQAR, BPE | count capacity in chunks; organise before entry |
| 3 value | arriving | learned KV eviction | release as its own operation; surprise→storage, value→hold; the currency tag |
| 4 readout | yes | logits, ACT, calibration | separate d′ from criterion; meta-d′ as the monitor's score |
| 5 window | partly | sliding window, wait-k | commit at the revision edge inside an LLM |
