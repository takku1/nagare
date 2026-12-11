# traditional-ai/: the brain/ research recast as mainstream machine learning

Status: **v0.1**, 2026-12-10. A translation layer, not a Nagare decision.

## What this is

`brain/` studies one problem across 15+ disciplines: the **bounded present** (`../UNDERLYING-ANALYSIS.md`). An agent must carry part of the past forward, either as **storage** (cue-addressed, needs a key) or as **presence** (a small state that drives every step without being asked). Five math cores govern it: gate/hold, capacity/compression, value selection, noisy readout, time window.

This directory asks one question of every part of that research: **what would it look like built the way mainstream AI builds things?** That means neural nets trained by gradient descent, transformers and their recurrent cousins (SSMs, linear attention, LSTMs), RL, pretrained LLMs, and agent scaffolds.

It also notes where mainstream ML has *already* arrived at the same idea under another name, where it has not, and what `brain/` would add.

**Relation to Nagare.** `docs/STATUS.md` records that Nagare declined the single machine (S, R, H, o) as *its* architecture, because it uses supplied modules and oracle relevance labels. That decision stands. This directory is the other road: the conventional, engineered version, useful as a baseline, a source of prior art, and a comparison arm (gated DeltaNet is already one in Sprint 3).

## Layout

```
traditional-ai/
├── README.md                     this file, plus the one-page Rosetta table below
├── DESIGN.md                     THE main design / engineering doc: goals, requirements, architecture,
│                                 interfaces, training, verification, milestones, risks, decisions
├── sources.md                    ML references, with verification labels
├── 00-primer/                    traditional AI, from neurons to agents (what each piece is and does)
│   ├── 01-networks-and-training.md
│   ├── 02-recurrence-gating-ssm.md
│   ├── 03-transformers-and-attention.md
│   ├── 04-memory-beyond-context.md
│   └── 05-rl-agents-interp-eval.md
├── 01-core/                      UNDERLYING-ANALYSIS recast in ML terms
│   ├── 01-bounded-present-in-ml.md       storage vs presence inside a transformer
│   └── 02-five-cores-in-ml.md            each core: the ML evidence for it, the ML gap
├── 02-disciplines/               one file per brain/ directory: concept → ML equivalent → design
│   ├── 01-neuroscience.md          02-math-models.md          03-cognitive-psychology.md
│   ├── 04-gestalt.md               05-neuropsychology.md      06-developmental.md
│   ├── 07-psychophysics.md         08-comparative-cognition.md 09-cognitive-science.md
│   ├── 10-affective.md             11-psycholinguistics.md    12-computational-psychiatry.md
│   ├── 13-phenomenology.md         14-evolutionary.md         15-embodied.md
│   └── 16-consciousness.md         17-philosophy.md
├── 03-architecture/              the single machine built as a conventional model
│   ├── 01-held-present-transformer.md    HPT: design, shapes, losses
│   ├── 02-training-recipe.md             pretraining, auxiliary heads, RL gate, curriculum
│   └── 03-regimes-as-hyperparameters.md  the parameter regime map as LLM failure modes
├── 04-evaluation/
│   ├── 01-benchmark-map.md               brain battery ↔ ML benchmarks
│   └── 02-lesions-and-readouts.md        LPH as activation patching; PSY-R for LLMs
└── code/
    ├── hpt.py                            PyTorch reference of the HPT block (runs; CPU)
    └── test_hpt.py                       smoke tests: shapes, hold/update, lesions, eviction
```

## Reading paths

| Goal | Path |
|---|---|
| the one design / engineering doc | `DESIGN.md` |
| I know ML, show me what brain/ claims | `01-core/01`, `01-core/02`, then `03-architecture/01` |
| I know brain/, show me the ML | `00-primer/` in order, then `02-disciplines/` for your directory |
| what would we actually build | `03-architecture/` then `code/` |
| how would we test it | `04-evaluation/` |

## The Rosetta table (one page)

| brain/ concept | Mainstream ML equivalent | Status in ML |
|---|---|---|
| storage S, delta write `S ← S + η(v − Sk)kᵀ` | DeltaNet / Gated DeltaNet state; fast-weight programmers; Titans' neural memory | **exists, identical equation** |
| slow storage (consolidated) | the pretrained weights | exists |
| presence H | the recurrent state of an RNN/SSM; the residual stream at the current position | exists, but never separated from storage or tested causally |
| retention window R_t | sliding-window attention; ALiBi/FoX decay; HiPPO / S4 history projection | exists |
| protention π_t | next-token prediction; multi-token prediction; speculative-decoding drafts | exists (it is the training objective) |
| gate (hold vs update) | LSTM/GRU gates; Mamba's selective Δ; FoX forget gate; Gated DeltaNet α | **exists; Mamba showed LTI SSMs fail selective copying, the §3.1 claim** |
| capacity law N ≈ d / 2ln(M/ε) | superposition (toy models); linear-attention key capacity; associative-recall (MQAR) vs state size | exists |
| compression into chunks | BPE tokenization; slot attention; KV merging; summarization | partial |
| value of holding (VoH) entry | learned KV retention / eviction (TRIM-KV, KV Policy, ForesightKV) | **arriving 2025–26** |
| release as its own operation (Belady) | KV eviction; MemGPT paging; DNC free gates | partial, rarely evaluated separately |
| surprise drives storage, not holding | Titans gates memory writes by gradient "surprise" | consistent |
| monitor (occupancy, currency, own d′) | DNC usage vector; confidence heads; LLM meta-d′ studies | partial; currency mostly missing |
| readout by evidence accumulation | logits as log odds; ACT/PonderNet halting; self-consistency voting; test-time compute | exists |
| commit at the edge of the revision window | wait-k simultaneous translation; streaming ASR lookahead | exists outside LLMs |
| lesion double dissociation | ablation, activation patching, amnesic probing | exists; null-control discipline weak |
| decodable ≠ used | probing vs causal intervention (control tasks, amnesic probing) | exists |
| development as ordered control onset | curriculum learning; phase changes (induction heads, grokking) | exists |
| evolution as elaboration | frozen base + adapters; progressive nets; model growth | exists |
| clinical regimes | repetition loops (perseveration), salience capture / sycophancy, hallucination (precision), temperature (gain) | exists as failure folklore, not as one parameter map |
| global workspace | Perceiver latent bottleneck; shared-workspace modules; residual stream | partial |

The short version: **mainstream ML has built almost every part, separately, under other names. What it lacks is the split between storage and presence as a tested engineering criterion, release as its own learned operation, a currency-aware monitor, and one parameter map tying failure modes together.** That gap is `brain/`'s contribution, restated in ML terms.

## Conventions

- Labels follow `brain/`: [LIT] consensus, [DEBATED], [CONJ] conjecture. Source labels: [K] known literature not re-fetched this session; [V] verified by web search on 2026-12-10 (see `sources.md`).
- Paths are relative to `brain/`.
