# nagare/dfo: DFO standalone track

Code for `docs/current/nagare-dfo-v0.5.html`. Depends only on numpy, scipy and torch (pinned: torch 2.15.0, numpy 2.2.6).
Nothing here imports `nagare/rdm/`, except `tests/test_parity_native.py`, which loads `rdm/medium.py` by path to check D0-A parity.

| File | What |
|---|---|
| `graph.py` | standalone graph (PCG64 314159) and factorial graph (314161), SCC check, rejection cap, SHA-256 |
| `tasks.py` | u ∈ R^41 token contract, selection/reselection and composition generators, disjoint train/eval streams |
| `model.py` | `DFO` and `ARMS`, the arm registry (spec §00) |
| `stats.py` | paired-t power, joint-gate power, gate check |
| `a2_ref.py` | D0-A: independent reimplementation of native A2 |
| `run_gate.py` | learnability gate + first diagnostic → `results/dfo_gate.jsonl` |
| `measure.py` | rejection counts, autograd memory, power table → `results/dfo_measure.json` |

From `nagare/`:

```
py -m pytest dfo/tests -q                                          # 49 smoke + 3 parity
py dfo/run_gate.py --arm D0 --binding two_token --seed 100
py dfo/measure.py
```

All results are [DEV] (seeds 100-102). Confirmation seeds start at 200 and stay untouched until the protocol is frozen.
