# Primer 4: memory beyond the context window

Once the window is bounded, a model must choose what to keep. ML has four families of answers. Each corresponds to a brain/ operation.

## 1. KV-cache compression and eviction (keep a subset of the past)

| Method | Rule | brain/ reading |
|---|---|---|
| StreamingLLM (Xiao et al. 2023) [K] | keep sink tokens + a recent window | retention window R_t + a fixed anchor |
| H2O (Zhang et al. 2023) [K] | keep "heavy hitters" with high cumulative attention | salience-based entry: past use as a proxy for future use |
| SnapKV (Li et al. 2024) [K] | select by attention from an observation window at the prompt's end | relevance cued by the query, like a retro-cue |
| **TRIM-KV** (ICLR 2026) [V] | learn a per-token retention score by distillation from a frozen LLM, with a capacity loss; evict the lowest | **learned VoH**; the paper argues recent attention is a poor proxy for future importance |
| **KV Policy** (Moschella et al., ICML 2026) [V] | a small RL agent per head ranks tokens by predicted future usefulness | entry/release as an action trained on downstream reward: PBWM in ML form (`../../affective/ai/spec.md`) |
| **ForesightKV** (2026) [V] | eviction as an MDP for long reasoning traces | Belady under uncertainty |
| **IndexMem** (2026) [V] | evicted tokens are absorbed into an online latent memory that feeds attention a residual | release to storage instead of to nothing |

The 2026 direction is exactly the VoH rule of `../../UNDERLYING-ANALYSIS.md` §3.3: **rank by predicted future use, not by past salience**. ML reached it from systems engineering (cache budgets), without the cognitive framing.

## 2. Recurrent compression (fold the past into a fixed state)

Recurrent Memory Transformer, Infini-attention (Munkhdalai et al. 2024), Gated DeltaNet hybrids, Titans [K/V]. The past is compressed into a matrix or small network. This is *storage* S in brain/ terms: content comes back only through a query.

## 3. Retrieval (store externally, fetch by key)

- **RAG** (Lewis et al. 2020) [K]: embed documents, retrieve top-k by similarity, put them in context.
- **Memorizing Transformers** (Wu et al. 2022) [K]: kNN lookup into a large cache of past keys and values.

Retrieval is the storage route to re-acquiring information (§1 of the analysis: "retrieve from storage, when a cue is available"). It fails exactly when no good cue exists at use time, which is when brain/ says presence is needed.

## 4. Explicit, controller-managed memory

- **Neural Turing Machine / DNC** (Graves et al. 2014, 2016) [K]: a differentiable memory matrix with learned read/write heads. The DNC keeps a **usage vector** (which slots are occupied) and **free gates** (release a slot after reading). It is the clearest prior art for slots with an occupancy monitor and an explicit release operation.
- **MemGPT / Letta** (Packer et al. 2023) [K]: the LLM manages its own context like an OS manages pages, moving text between a main context and external storage with function calls. A 2026 survey notes MemGPT lacks systematic quantitative comparison with other eviction strategies [V].
- **A-MEM** (2025) [V]: Zettelkasten-style linked notes that update one another; no eviction step.
- **Learned memory control** ("Memory as a Controlled Process", 2026) [V] and benchmarks such as AgentMemBench and LongMemEval [V]. One 2026 paper reports that high recall without lifecycle management *hurts* downstream performance [V]: stale holds, the currency failure of `../../neuropsychology/` (confabulation).

## 5. Weights (consolidation)

Fine-tuning, continual learning (EWC, Kirkpatrick et al. 2017; replay), model editing (ROME, Meng et al. 2022) [K]. This is slow storage. Catastrophic forgetting is the failure that hippocampal–cortical consolidation is thought to avoid (`../../01-neuroscience/09-hippocampus-and-memory.md`).

## Mapped to the single machine

| Machine part (`../../UNDERLYING-ANALYSIS.md` §4) | ML family |
|---|---|
| S storage | weights (slow), DeltaNet/Titans state (fast), RAG index (external) |
| R retention | sliding window, StreamingLLM recent tokens, FoX decay |
| H slots | memory tokens (RMT), DNC slots, MemGPT main context |
| entry rule (VoH) | TRIM-KV / KV Policy retention scores |
| release rule (Belady) | eviction policy; DNC free gates; MemGPT page-out |
| monitor o | DNC usage vector; attention-sink default; agent "memory status" prompts |

What ML lacks is the integration. These pieces are built by different communities for different reasons (throughput, cost, agent UX). Nobody tests them with the clamped-query presence test, and none have a currency signal (is this held item still about *now*?).
