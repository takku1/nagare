# Paradigms and benchmarks

| Paradigm | Input | Measure | Signature |
|---|---|---|---|
| Systematicity probes | train on some role–filler combinations, test on held-out ones | generalization accuracy | classical: perfect; standard neural networks: fail |
| SCAN (Lake & Baroni 2018) | commands → actions; held-out primitive ("jump") or length | exact match | seq2seq near 0% on add-primitive splits |
| COGS (Kim & Linzen 2020) | sentences → logical forms; structural generalization | exact match | transformers fail structural splits |
| Multi-step composition (Dziri et al. 2023) | multiplication, puzzles with depth k | accuracy vs k | exponential-like decay with depth |
| Illusory conjunctions | brief multi-feature displays under load | feature-swap errors | binding fails under attention load |
| ACT-R fan effect (Anderson 1974) | facts sharing concepts | recognition RT vs fan | RT rises with the number of associations (spreading activation divided) |
| Dual-task PRP | two tasks at short SOA | RT2 vs SOA | serial bottleneck slope −1 |
| VSA capacity | N bound pairs in dimension d | unbinding accuracy | breakdown at N ≈ d / log M |
