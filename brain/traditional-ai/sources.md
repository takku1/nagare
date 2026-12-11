# Sources for traditional-ai/

**Labels:**
- **[V]** verified by web search on 2026-12-10; URL given.
- **[K]** well-known literature cited from background knowledge, not re-fetched this session. Check before quoting numbers.

brain/-side sources stay in `../sources.md` and each discipline's `maps/`.

## Verified this session [V]

| Work | Used for | URL |
|---|---|---|
| Behrouz et al., *Titans: Learning to Memorize at Test Time*, NeurIPS 2025 | surprise-gated neural memory = storage | https://arxiv.org/abs/2501.00663 |
| Google Research, *Titans + MIRAS* (Dec 2025) | follow-up surprise metrics | https://www.research.google/blog/titans-miras-helping-ai-have-long-term-memory/ |
| *Titans Revisited* (Oct 2025) | reimplementation; chunking limits | https://arxiv.org/html/2510.09551v1 |
| Yang, Kautz & Hatamizadeh, *Gated Delta Networks*, ICLR 2025 | delta-rule storage with decay gate | https://arxiv.org/abs/2412.06464 |
| Yang et al., *Parallelizing Linear Transformers with the Delta Rule* (DeltaNet) | delta-rule storage | https://arxiv.org/abs/2406.06484 |
| NVIDIA NeurIPS 2026 slides (Gated DeltaNet-2; Qwen3-Next adoption) | decoupled erase/write | https://neurips.cc/media/neurips-2026/Slides/148191_0v6yUfK.pdf |
| Lin et al., *Forgetting Transformer*, ICLR 2025 | forget gate in softmax attention | https://arxiv.org/abs/2503.02130 |
| Bui et al., TRIM-KV, ICLR 2026 | learned retention scores by distillation | https://arxiv.org/abs/2512.03324 |
| Moschella, Manduchi & Sener, *Learning to Evict from Key-Value Cache*, ICML 2026 | RL eviction by future usefulness | https://arxiv.org/abs/2602.10238 |
| ForesightKV (Feb 2026) | eviction as an MDP | https://arxiv.org/html/2602.03203v1 |
| IndexMem / learned eviction with latent memory (May 2026) | evicted tokens to latent memory | https://arxiv.org/abs/2605.25475 |
| *Do LLMs Know What They Know? Measuring Metacognitive Efficiency with SDT* (2026) | meta-d′ / M-ratio for LLMs | https://arxiv.org/abs/2603.25112 |
| Dai (2026), confidence-scale design | scale format changes M-ratio | https://arxiv.org/abs/2603.09309 |
| Steyvers & Peters (2025), *Metacognition and Uncertainty Communication* | review | https://arxiv.org/abs/2504.14045 |
| *Language Models Do Not Have Human-Like Working Memory* (2025) | n-back solvable by lookup | https://arxiv.org/abs/2505.10571 |
| *Strong Memory, Weak Control: Executive Functioning in LLMs* (2025) | span above norms, no EF correlation | https://arxiv.org/abs/2504.02789 |
| *Self-Attention Limits Working Memory Capacity* (NeurIPS 2024) | attention entropy with n | https://nips.cc/virtual/2024/102121 |
| A-MEM (2025) | linked-note agent memory | https://arxiv.org/abs/2502.12110 |
| *Memory in the LLM Era* (2026) | survey; MemGPT lacks quantitative comparison | https://arxiv.org/abs/2604.01707 |
| AgentMemBench (2026) | memory-management benchmark | https://arxiv.org/abs/2608.00009 |
| *Memory as a Controlled Process* (2026) | learned memory management | https://arxiv.org/abs/2607.13591 |
| *Fortunate Recall* (2026) | lifecycle management; stale recall hurts | https://arxiv.org/abs/2609.10413 |
| MemFit (2026) | tiered memory with decay | https://arxiv.org/abs/2610.00872 |

## Background literature [K]

**Architectures.** Vaswani et al. 2017 (transformer); Hochreiter & Schmidhuber 1997 (LSTM); Cho et al. 2014 (GRU); Beck et al. 2024 (xLSTM); Gu et al. 2020 (HiPPO), 2022 (S4); Gu & Dao 2023 (Mamba); Dao & Gu 2024 (Mamba-2); Orvieto et al. 2023 (LRU); De et al. 2024 (Griffin); Schlag, Irie & Schmidhuber 2021 (fast-weight programmers); Ba et al. 2016 (fast weights); Sun et al. 2024 (TTT); Ramsauer et al. 2021 (Hopfield = attention); Geva et al. 2021 (MLP as KV memory); Shazeer et al. 2017, Fedus et al. 2021 (MoE); Jaegle et al. 2021 (Perceiver); Goyal et al. 2022 (shared global workspace); Dehghani et al. 2019 (universal transformer); Graves 2016 (ACT); Banino et al. 2021 (PonderNet); Su et al. 2021 (RoPE); Press et al. 2022 (ALiBi); Locatello et al. 2020 (slot attention); Schlag et al. 2019 (TP-Transformer).

**Memory.** Graves et al. 2014 (NTM), 2016 (DNC); Bulatov et al. 2022 (RMT); Wu et al. 2022 (Memorizing Transformers); Munkhdalai et al. 2024 (Infini-attention); Lewis et al. 2020 (RAG); Packer et al. 2023 (MemGPT); Xiao et al. 2023 (StreamingLLM); Zhang et al. 2023 (H2O); Li et al. 2024 (SnapKV); Arora et al. 2023 (Zoology / MQAR); Liu et al. 2020 (learned cache replacement imitating Belady); Kirkpatrick et al. 2017 (EWC); Meng et al. 2022 (ROME).

**Phenomena.** Olsson et al. 2022 (induction heads); Elhage et al. 2022 (superposition); Liu et al. 2023 (lost in the middle); Hsieh et al. 2024 (RULER); Kuratov et al. 2024 (BABILong); Holtzman et al. 2020 (degeneration); Power et al. 2022 (grokking); Schaeffer et al. 2023 (emergence as metric artefact); Achille et al. 2019 (critical learning periods); Dziri et al. 2023 (Faith and Fate); Lake & Baroni 2018 (SCAN); Kim & Linzen 2020 (COGS); Sharma et al. 2023 (sycophancy); Kadavath et al. 2022 (LMs know what they know); Guo et al. 2017 (calibration).

**Psycholinguistics with LMs.** Linzen, Dupoux & Goldberg 2016; van Schijndel & Linzen 2021; Oh & Schuler 2023; Hale 2001; Levy 2008.

**RL and agents.** Sutton & Barto 2018; Doya 2002; Schulman et al. 2017 (PPO); Wang et al. 2018 (meta-RL); Hafner et al. 2020–2023 (Dreamer); LeCun 2022 (JEPA); Ouyang et al. 2022 (RLHF); Wei et al. 2022 (CoT); Wang et al. 2022 (self-consistency); Sumers et al. 2023 (CoALA); Ma et al. 2019 (wait-k).

**Interpretability.** Hewitt & Liang 2019 (control tasks); Elazar et al. 2021 (amnesic probing); Heimersheim & Nanda 2024 (activation patching); Bricken et al. 2023, Templeton et al. 2024 (SAEs); Bullinaria & Chater 1995 (dissociations in homogeneous nets); Crawford & Garthwaite 2005 (single-case statistics).

**Bio-inspired.** Cueva & Wei 2018, Banino et al. 2018 (grid/ring codes emerge); Dasgupta et al. 2017 (FlyHash); Iyer et al. 2022 (active dendrites); Miyato et al. 2025 (AKOrN); Rusch & Rus 2025 (LinOSS); Butlin et al. 2023 (consciousness indicators); Kaplan et al. 2020, Hoffmann et al. 2022 (scaling laws); Sutton 2019 (bitter lesson).
