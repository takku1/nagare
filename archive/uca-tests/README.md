# uca-tests — reference implementation and experiments for UCA revision 11

Spec: [`unified-computational-architecture-rev11.md`](unified-computational-architecture-rev11.md) (resource-bounded program synthesis with endogenous decomposition, refinement, composable certificates and learned metareasoning).

**Current fabric specification: [`unified-computational-architecture-rev16.md`](unified-computational-architecture-rev16.md)** (group-action recurrent fabric; complete, consolidated and standalone). Target sheet: [`target-benchmarks.md`](target-benchmarks.md). Research validation memos: [`research/`](research/). Code in `../osc/`. Rev15 (and its pre-review copy) is archived in [`docs/archive/2026-12-10-uca-rev15/`](../docs/archive/2026-12-10-uca-rev15/); revisions 12–14, the theory note and the benchmark draft in [`docs/archive/2026-12-09-uca-rev12-rev14/`](../docs/archive/2026-12-09-uca-rev12-rev14/). Rev11 below is the paused program-synthesis track.

Review decisions for rev11 (what was adopted or rejected from external reviews, and why): [`reviews/rev11-review-decisions.md`](reviews/rev11-review-decisions.md).

Revisions 4–9 (rev9 in `docs/archive/2026-12-09-uca-rev9/`; specs, reports, preregistrations, sweep and diagnostic scripts, sealed results) are archived in [`docs/archive/2026-12-09-uca-rev4-rev8/`](../docs/archive/2026-12-09-uca-rev4-rev8/). Archived scripts expect to sit in `uca-tests/experiments/`; copy one back to rerun it.

| Path | Contents |
|---|---|
| `uca/core.py` | Typed blocks, overlays, atomic publish with version-validated reads |
| `uca/runtime.py` | Resource reservations, enforced meters, legal-subset selection |
| `uca/certs.py` | Certificate rules, decision intervals, certified solve-to-decision chain |
| `uca/measures.py`, `placeholder.py`, `substrate.py`, `rev5.py` | Exact measures, subgoal lifecycle, rev4–rev5 contracts (kept: tested) |
| `uca/fabric.py` | Learned model from rev6–rev8 (kept: tested). `construct.py`, `fabric_token.py`, `fabric_torch.py` are archived in `docs/archive/2026-12-09-uca-rev4-rev8/uca/` |
| `uca/library.py` | Procedure extraction, generalization, qualification, probation |
| `uca/backward.py` | Backward chaining by exact inverses (3 inputs) |
| `uca/synth.py` | R8b: forward, backward, factorization, bidirectional search, learned and heuristic ordering, independent verifier; `bound=True` turns on 11.1 depth pruning |
| `uca/reference.py` | Exhaustive reference solver: least tree cost $V^\star$ (S19), intermediate-state leaves, straight-line costs |
| `uca/bounds.py` | Phase 11.1 structural lower bounds (S5, S11, S13, S21) |
| `uca/ledger.py` | Event ledger: provisional and settled charges, failure cost (S2, S18, S20) |
| `experiments/run_r8b.py` + `preregistration_r8b.json` | Sealed R8b run → `results/r8b_original.json` |
| `experiments/replay_r8b.py` | Per-task R8b replay on the lab runner → `results/r8b_rows.jsonl`, `r8b_replay.json` |
| `experiments/optimality_r8b.py` | Phase 10.2: true optima of every R8b task → `results/r8b_optimum_rows.jsonl` |
| `experiments/phase11_1_bounds.py` | Phase 11.1: runs layer B (the exit criterion), then a descriptive bounded-vs-unbounded comparison → `results/p11_1_rows.jsonl`, `p11_1_summary.json` |
| `uca/lab/` | Experiment harness: resumable per-task rows with a memory ceiling (`runner`), acceptance, gate, S3 admission and S20 failure-cost functions (`analysis`), four-channel non-interference check (`noninterference`) |
| `tests/contracts/` | Layer C/V: integrity (incl. ledger conservation), certificates, verification (verifier qualification, non-interference with positive controls, reference solver), search (incl. metamorphic) |
| `tests/contracts/bounds/` | Layer B: exhaustive admissibility of every pruning bound against reference optima, from initial and intermediate states, with positive controls |
| `tests/properties/` | Layer P: Hypothesis soundness of every decomposition step and accepted derivation |
| `tests/lab/` | Layer L: runner, acceptance and gate functions on synthetic rows with known answers |
| `conformance/` | Read-only probes of `Z:\wilderbeast` and `Z:\chilicrisp` |

```powershell
cd Z:\ldgn\uca-tests
py -m pytest                       # all layers
py -m pytest tests/lab tests/properties   # harness + properties only
py -m pytest tests/contracts/bounds      # layer B: the phase 11.1 exit criterion
py experiments\phase11_1_bounds.py # 11.1: layer B, then the descriptive comparison (--limit N for a smoke run)
py experiments\run_r8b.py          # R8b (long; run once per preregistration)
```
