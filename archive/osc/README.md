# osc: group-action recurrent fabric testbed (UCA rev16)

Spec: `../uca-tests/unified-computational-architecture-rev16.md` (complete and standalone). Implementation map and registry names: spec §14. Consumers use only `osc/api.py` (contract 16.0, spec §12). Module names keep the `15` suffix so development rows reproduce.

| Path | Contents |
|---|---|
| `osc/fabric15.py` | Rev15 fabric: context and query registers, gate modes G0–G2, coupling ablation, frozen fabric, sum dynamics, instrumentation; `RealBil15` control |
| `osc/baselines15.py` | Rev15 model registry: GX variants, mechanism-isolation ladder (C-BIL, C-RBIL, C-BGRU, C-FHRR, A-COUP, A-FROZ, A-OMEGA, A-NQ, C-TF), parameter matching |
| `osc/tasks15.py` | Rev15 task suite: core, chains, distractors, kk, role, pipeline, held-out, joint sets |
| `osc/api.py` | Consumer-agnostic interface contract: `FabricConfig`, `FabricState`, `FabricCore.step/features`, `save`/`load` |
| `experiments/run15.py` | Trainer and evaluator (per-arm LR grid, held-out evaluation, joint training, explicit sizes, gate instrumentation) |
| `experiments/sweep15_dev.sh` | Rev15 development sweep (dev seeds 100–102) → `results/dev15_*.jsonl` |
| `osc/fabric14.py`, `tasks14.py`, `baselines14.py`, `experiments/run14.py` | Rev14 code, frozen for reproducing `results/dev14_*` rows |
| `osc/geo2.py`, `controls.py`, `models_full.py`, `tasks_geo.py`, `experiments/geometry*.py` | Rev13 / rev13.1 code and conventional baselines (IRNN, ORNN, LRU) |
| `osc/models.py`, `tasks.py`, `experiments/smoke.py` | Rev12 smoke test (frozen) |
| `tests/` | Unit tests (`test_rev15.py` covers the fabric and the API; `test_analysis15.py` the statistics and gate functions) |

```powershell
cd Z:\ldgn\osc
py -m pytest
py experiments\run15.py --kinds GX15,BIL15 --tasks role,bg4 --seeds 100 --lrs 0.001,0.003,0.01
bash experiments/sweep15_dev.sh
```
