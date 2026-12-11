# Target benchmark sheet (validated against public sources, 2026-12-09)

Consolidates the original target draft (archived in `docs/archive/2026-12-09-uca-rev12-rev14/targetbenchmark.md`) with a web check of every public frontier number and a check of every substrate target against our own evidence and the rev16 spec.

**Status.** These are **long-term engineering targets**, not rev16 gates. They do not change any preregistered gate (rev16 §8, §10). The only targets that bind now are in §5.

## 1. What the web check changed

Frontier numbers in the draft came from aggregators. Checked against official boards where possible:

| Benchmark | Draft "frontier" | Best-supported current figure | Verdict |
|---|---|---|---|
| GPQA Diamond | 97% | ≈ 96.8% (aggregator); widely described as saturated | **plausible** |
| Humanity's Last Exam | 55% | ≈ 60.9% without tools, 65.0% with tools (aggregator); a 1,000-question HLE-Diamond subset launched Sep 2026, and its scores aren't comparable | **stale**: the draft's 65% target is already reported with tools |
| ARC-AGI-2 | 96% | ≈ 95.8% top; ≥ 9 models above 92.5% (aggregators) | **plausible**; verify on the ARC Prize board (public vs semi-private sets differ) |
| FrontierMath T1–3 | 95% | 95.1% on **v2** (338 problems, error-corrected June 2026) | **correct, but name v2**: v1 scores are not comparable |
| SWE-bench Verified | 84% | vendor self-reports 96–97%; the official swebench.com board shows 79.2%; OpenAI no longer evaluates on it | **drop**: retired at the frontier, and vendor vs official differ by ~17 pp |
| SWE-bench Pro | 93% | 93% is a **vendor self-report**; Scale's standardized board tops out at 61.5% | **wrong basis**: use the standardized board |
| Terminal-Bench | 84.7% | official Terminal-Bench **4.0**: 58.2% top | **wrong**: unverifiable version; the official current top is far lower |
| FrontierSWE | 70% | sources disagree, 37.2% (Mercor v2) to 88.2% (aggregator); v1 and v2 not comparable | **unverifiable**: name v2 and use Epoch's page |
| SimpleQA Verified | 94% | no verified 2026 top found; tool use gives near-perfect scores, so the benchmark is defined **without tools** | **unverified** |
| SimpleBench | 94.9% | ≈ 86.6% top vs a human baseline of 83.7% (n = 9); one outlier source says ≈ 95% | **likely wrong**: matches only the outlier |
| AIME | — | saturated | keep only as a sanity check |

**Rules adopted from this check:**
1. Every external number names its **version, tool setting and board** (official vs vendor-reported). The draft mixed these, which caused most of its errors.
2. Retired or saturated benchmarks are dropped as targets: SWE-bench Verified, AIME, and, soon, GPQA Diamond.
3. Targets are set against the **official standardized board** and re-checked when the Stage-5 comparison is preregistered, not before. Every frontier figure above will be stale by then.

## 2. Frontier capability targets (Stage 5+, revised)

| Benchmark (version, setting, board) | Current best (official, Dec 2026) | Target |
|---|---|---|
| Humanity's Last Exam (full set, no tools; HLE-Diamond reported separately) | ≈ 61% | ≥ frontier + 5 pp |
| ARC-AGI-2 (semi-private, ARC Prize board) | ≈ 96% | ≥ frontier |
| FrontierMath v2, Tiers 1–3 (Epoch) | 95.1% | ≥ frontier |
| SWE-bench Pro (Scale standardized, public set) | 61.5% | ≥ frontier + 10 pp |
| Terminal-Bench 4.0 (tbench.ai) | 58.2% | ≥ frontier + 10 pp |
| FrontierSWE v2 (Epoch / public leaderboard) | unresolved | ≥ frontier |
| SimpleQA Verified (no tools, Kaggle board) | unverified | ≥ frontier |
| SimpleBench (official board) | ≈ 86.6% (human 83.7%) | ≥ frontier |
| fresh private task suites | — | required at Stage 5; public sets will be saturated |

Uniform targets of 98–99% are deliberately dropped. Several of these sets have label noise or ambiguity, so the reachable ceiling is below 100%, and a target above it would be a target on noise.

## 3. Substrate targets: checked against our evidence

| Metric | Draft min / stretch | Check | Revised |
|---|---|---|---|
| recall120 | 99 / 100% | met in development (3 dev seeds) | keep |
| recall 1,024 / 16,384 steps | 95 / 90% | feasible for near-neutral memory (E1), but backprop through 16k steps is costly; needs truncated BPTT or a stated budget | keep, with the training budget declared |
| binding 4 pairs | 99 / 100% | met in development: pair-correct 0.989–0.996 | keep |
| **binding 16 / 64 pairs** | 95 / 90% | **impossible on current tasks**: the vocabulary has 8 keys and 8 values. Capacity must also grow with stored pairs (E2; Arora et al. 2023, Zoology), so N = 39 units cannot hold 64 pairs | **redefine**: needs a larger key/value vocabulary, and is reported as a capacity curve (pair-correct vs state reals), never at a fixed size |
| swap-twin pair-correct | 95 / 99.9% | consistent with H3a (0.8) and H1 (0.9) | keep as a target above the gate |
| single transformation | 99 / 100% | met in development: transform20 1.000 | keep |
| unseen transformation composition | 95 / 99% | transform_perm 0.989–1.000 in development; held-out combinations not yet tested | keep |
| **single-hop composition** | 95% | met in development (1.000 ×3) after the query register (rev16 §4.4, E16–E18) | keep; now an H1 gate (≥ 0.95) |
| two-hop / ten-hop | 99 / 90% | needs the re-entrant query (Stage 3); ten-hop needs iterated re-entry, not specified | two-hop: keep at Stage 3. Ten-hop: research target, unspecified mechanism |
| 2× / 10× length | 95 / 85% | the 2× case is H2a | keep |
| seed reliability | 95 / 100% | rev16 gates at 0.9 | target 0.95; the gate stays 0.9 |
| divergence rate | 0% | §4.4 counts divergence as failure | keep |

## 4. Other sections: what holds

- **Language modeling (draft §3):** matched-baseline ratios (loss, bits per byte, tokens, FLOPs, memory, latency) are the right form. 0.1× stretch targets are aspirational: no published architecture has shown 10× compute efficiency at matched loss across scales. Each one is measured on a scaling curve, not at a single size.
- **Long context (draft §4):** use RULER (Hsieh et al. 2024, NVIDIA). It shows that *claimed* and *effective* context differ widely: only about half the models that claimed ≥ 32K held up at 32K. Report effective length by RULER's threshold. The draft's distinction between lossless and semantic memory is correct and is kept.
- **Learning, fabric, internal thought, self (draft §5–§8):** these are our own proposed metrics, with no public frontier values. Each becomes a gate only with a task definition, matched nulls and a matched-compute control, as the draft says. They map onto rev16 H5/H6 (adaptive vs fixed), Stage 4 (endogenous) and H8–H11 (rev16 §2).
- **Reliability and safety (draft §9):** keep, with each metric tied to a named public evaluation when one exists.
- **Scaling milestones (draft §10) and the Pareto objective (draft §11):** keep as stated. They are framed correctly as proposals, not predictions.

## 5. What binds now (rev16, ≈ 7,256 parameters)

| Target | Value | rev16 gate it sits above | Development status |
|---|---|---|---|
| recall120 | ≥ 99% | H1 | met |
| recall240 / 2× extrapolation | ≥ 99% / ≥ 95% | H2a | **failing** in development: 0.00–0.76 (rev16 E24) |
| binding_graded P = 4, pair-correct | ≥ 95% | H1 (0.9), H3a (0.8) | met (≥ 0.989) |
| binding P = 16, pair-correct | ≥ 90% | none: needs a larger vocabulary and state; a capacity curve | not defined yet |
| transform | ≥ 99% | H1 | met |
| held-out non-commutative composition | ≥ 95% | H7 | **failing**: 0.23–0.30 held out vs 1.000 in distribution (E24) |
| single-hop composition | ≥ 95% | H1 (both orders) | met in development (1.000 ×3) |
| advantage over the best matched-prior control | ≥ 5 pp | H3e (δ = 0.05, capacity score) | **not met** on binding: rungs tie (E23, E26). Operator chains (E27) show a small, three-seed phasor edge over a real rotation control |
| seed reliability | ≥ 95% | §10 (0.9) | 3/3 dev seeds on the passing tasks |
| context control (role conflict) | ≥ 95% | H-CTRL | met with the state gate (0.997–0.998); token gate fails (E22) |
| one checkpoint, six core tasks | ≥ 95% each | H-JOINT | mean 0.95–0.98, but binding falls to 0.81–0.88 (E25) |
| operator chain of 4 | ≥ 95% | T-LIMIT (i) | met in development with operator action (0.994–0.999, 3,000 steps); a real model with rotation pairs reaches 0.83–0.97, so credit is mostly the rotation action (E27); chain8 failing |

**Ceiling warning for H3e.** If GX and the matched-prior controls both reach ≈ 0.99 pair-correct, a 5 pp advantage is arithmetically impossible: the result is equivalence, by design. The advantage can only show where controls fall short: larger P, smaller state ($S^*$), longer gaps or composition. H3e should be read on the capacity curve, not at one easy point.

## Sources

- Aggregators (unverified; used only to locate figures): [BenchLM benchmarks](https://benchlm.ai/benchmarks), [BenchLM SWE-bench Pro](https://benchlm.ai/benchmarks/swe-bench-pro), [BenchLM SWE-bench Verified](https://benchlm.ai/benchmarks/swe-bench-verified), [BenchLM FrontierMath v2](https://benchlm.ai/benchmarks/frontiermathv2tiers13), [Benchleader](https://www.benchleader.com/benchmarks), [llm-stats SWE-bench Verified](https://llm-stats.com/benchmarks/swe-bench-verified), [Cyborb coding leaderboard](https://cyborb.ai/blog/coding-agent-leaderboard)
- Official or primary pages: [Humanity's Last Exam (Wikipedia)](https://en.wikipedia.org/wiki/Humanity%27s_Last_Exam), [FrontierMath (Wikipedia)](https://en.wikipedia.org/wiki/FrontierMath), [FrontierMath v2 analysis](https://www.digitalapplied.com/blog/epoch-frontiermath-v2-error-corrected-ai-benchmark-analysis), [OpenAI: why we no longer evaluate SWE-bench Verified](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/), [FrontierSWE v2 (Epoch)](https://epoch.ai/benchmarks/frontierswe), [FrontierSWE repo](https://github.com/Proximal-Labs/frontier-swe), [Mercor FrontierSWE v2 board](https://www.mercor.com/apex/oss-benchmarks/oss-frontier-swe-v2-leaderboard/), [SimpleQA Verified paper](https://arxiv.org/abs/2509.07968), [SimpleQA Verified (Epoch)](https://epoch.ai/benchmarks/simpleqa-verified), [SimpleBench](https://simple-bench.com/), [SimpleBench (Epoch)](https://epoch.ai/benchmarks/simplebench), [Pydantic SimpleBench page](https://pydantic.dev/models/benchmarks/simplebench/), [Digg: Fable 5.1 SimpleBench](https://digg.com/ai/zxho1xvr), [RULER paper](https://arxiv.org/abs/2404.06654), [RULER repo](https://github.com/nvidia/RULER)
- Internal: rev16 spec §3 (E1–E29), §8, §16; development rows `osc/results/dev14_*.jsonl`, `dev15_*.jsonl`.
