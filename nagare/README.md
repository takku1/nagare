# Nagare: reflexive dynamical media

Testbed for the Reflexive Dynamical Medium (RDM) theory: `docs/current/Nagare-RDM-Theory.md` (core law §4.0).
Current report: `docs/current/Nagare-Core-Report.md`. Project state: `docs/STATUS.md`.

```
nagare/
├── rdm/
│   ├── core.py         the core: sparse delta-write medium + now-key with learned gate; arms N0-N6 in CORE_ARMS
│   ├── medium.py       RDM-01 dense reference (parity source for core.py; graph builders, STE)
│   ├── protocol.py     two-phase training protocol (oracle fade, then reselection); no oracle at evaluation
│   ├── probes.py       causal probes (slot transplant, intermediate transplant)
│   ├── baselines.py    GRU / LSTM / Gated DeltaNet / Transformer baselines
│   ├── tasks.py        task suite (selection, reselection, presence, composition); NAGARE_HELD=dev|conf split
│   ├── tasks_base.py   shared generators
│   └── stats.py        gate statistics (Wilson, bootstrap, TOST, non-inferiority)
├── experiments/
│   ├── unified.py      one checkpoint, all gates (G1-G4) + transplant; schedules single/pairs/T/noteach
│   ├── suite.py        gate suite and the confirmation entry point (seeds 200+ only after freeze)
│   ├── compose.py, transplant_mid.py, interference.py, release_probe.py, report_probes.py   core diagnostics
│   └── report_tables.py tables for the core report
├── bench/              industry benchmarks: group word problems (S3/A5/S5), MQAR; run.py trains any arm or baseline
├── tests/              core invariants, parity, slot ops, arm equivalences (pytest)
└── results/            jsonl rows, logs/, figures/, ckpt/
```

Run: `py -m pytest tests -q` · `NAGARE_UNITS=128 py experiments/unified.py N1s 100 singleT 2500 6000` ·
`py bench/run.py s3 N6:128 100 --curriculum 0.5`

Rules: development seeds 100-102 are never evidence; preregister before confirmatory runs; failed arms are kept and
reported; matched parameters and reported state size for every comparison. Pre-core experiments, probes and the DFO
track are in `../archive/2026-12-11-nagare-pre-core/` (they import `rdm.*`; copy back to run).
