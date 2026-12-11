# psychophysics/: measuring discrimination, decision and confidence

Phase A covers general psychophysics. Phase B (`ai/`) turns it into a readout layer (PSY-R), a common measurement currency for every Nagare claim.

## Layout

```
psychophysics/
├── README.md · MANIFEST.md (8 public-domain raw texts) · references.md
├── 00-foundations/01-measurement-and-scaling.md       Weber [V], Fechner [V], Stevens, classical methods [V], Thurstone [V], psychometric function
├── 01-signal-detection/01-sdt-and-confidence.md       SDT, ROC, Peirce & Jastrow confidence [V], meta-d′, thresholds
├── 02-decision-dynamics/01-accumulation-and-speed-accuracy.md   SPRT, DDM closed forms, LBA, LCA, urgency, SAT, Hick, scalar timing
├── 03-integration-and-adaptation/01-cue-combination-inference-adaptation.md   Helmholtz [V], MLE cue combination, causal inference, Bayesian observer, normalization
├── paradigms.md · laws.md · maps/primary-sources.md · raw/
└── ai/   principles (PP1–PP12) · benchmarks (PB1–PB8) · dissociations (PD1–PD5) · mapping · spec (PSY-R + smoke tests S1–S4)
```

## Status

- **Phase A:** complete (v0.1).
- **Phase B:** complete (v0.1).

**Find of note.** Peirce & Jastrow (1885) contains above-chance discrimination at zero confidence, and a log-odds law of confidence.

**Gaps:**
- Weber's *De Tactu* (Latin) was not found.
- The open datasets are listed in MANIFEST but not downloaded.
