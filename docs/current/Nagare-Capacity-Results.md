# Capacity batch: completed development results

Generated from `nagare/results/bench.jsonl` and completed `nagare/results/weighted_plasticity/capacity_*/result.json` by `py nagare/bench/capacity_report.py`.

MQAR: 32 pairs, train/test length 256, vocabulary 1,024, 3,000 steps, lr 0.003, no curriculum.
Development results only. Missing rows mean unreported, not failed; this table does not establish whether a process is running.

Historical benchmark rows omit batch size; the saved capacity launch commands use the default 64. New campaign rows explicitly record batch=64.

| Model | Seed | Parameters | Token accuracy | Sequence accuracy | Backend | Evidence |
|---|---:|---:|---:|---:|---|---|
| TF:64:2 | 100 | 297,600 | 99.982% | 99.414% | cpu | bench.jsonl row 70 |
| TF:64:2 | 100 | 297,600 | 99.994% | 99.805% | cuda graph | capacity_gpu_TF-64-2_100 |
| GDN:64:32:2 | 100 | 183,364 | 0.214% | 0.000% | cpu | bench.jsonl row 74 |
| GDNi:64:32:2 | 100 | 183,364 | 0.934% | 0.000% | cuda graph | capacity_gpu_GDNi-64-32-2_100 |
| N1k:128 | 100 | 280,325 | 11.243% | 0.000% | cpu | bench.jsonl row 75 |
| N5k:128 | 100 | 280,838 | 89.807% | 2.344% | cpu | bench.jsonl row 76 |
| N5k:128 | 102 | 280,838 | 89.032% | 1.758% | cpu | bench.jsonl row 82 |
| N5k:128 | 101 | 280,838 | 87.579% | 1.758% | cpu | bench.jsonl row 83 |
| N5k:32:d30 | 100 | 67,910 | 88.031% | 1.367% | cpu | bench.jsonl row 78 |
| N5k:64:d16 | 100 | 136,838 | 91.150% | 2.734% | cpu | bench.jsonl row 79 |
| N5k:256:d4 | 100 | 593,414 | 45.111% | 0.000% | cpu | bench.jsonl row 89 |
| N5k:128:d16 | 100 | 280,838 | 99.438% | 83.008% | cpu | bench.jsonl row 87 |
| N5k:128:d32 | 100 | 280,838 | 99.969% | 99.023% | cpu | bench.jsonl row 88 |
| N5k:128:d32 | 100 | 280,838 | 99.969% | 99.023% | cuda graph | capacity_gpu_N5k-128-d32_100 |
| N5ke:128 | 100 | 280,838 | 89.801% | 2.930% | cpu | bench.jsonl row 81 |
| N5kl:128 | 100 | 280,838 | 10.760% | 0.000% | cpu | bench.jsonl row 80 |
| N7:128 | 100 | 280,838 | 74.255% | 0.000% | cpu | bench.jsonl row 86 |
| N7a2:128 | 100 | 280,838 | 54.218% | 0.000% | cpu | bench.jsonl row 84 |
| N7a8:128 | 100 | 280,838 | 87.329% | 0.195% | cpu | bench.jsonl row 85 |
| N8:128 | 100 | 280,838 | 49.036% | 0.000% | cpu | bench.jsonl row 90 |
| N8s:128 | 100 | 280,838 | 90.149% | 2.930% | cpu | bench.jsonl row 91 |
| N8w:128 | 100 | 280,838 | 79.834% | 0.000% | cuda graph | capacity_gpu_N8w-128_100 |
| N5k:128:d72 | 100 | 280,838 | 100.000% | 100.000% | cuda graph | capacity_gpu_N5k-128-d72_100 |

Each completed raw row is retained, including repeats; no best-run selection is applied.
Historical state counts are omitted because earlier rows predate the previous-drive accounting fix.
Degree sweeps also change fast-state size; changing N changes parameter count. These are not equal-budget architecture comparisons.
