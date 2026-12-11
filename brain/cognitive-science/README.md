# cognitive-science/: levels, architectures, binding

Phase A covers general cognitive science. Phase B (`ai/`) turns it into composition benchmarks and a VSA-slot spec.

## Layout

```
cognitive-science/
├── README.md · MANIFEST.md (2 public-domain raw texts; most of the field is copyrighted) · references.md
├── 00-foundations/01-levels-and-traditions.md     Boole [V], Hume [V], Marr, Fodor–Pylyshyn, symbol systems
├── 01-architectures/01-cognitive-architectures.md ACT-R (equations), Soar, GWT/LIDA, Spaun, Common Model; comparison with the HPM
├── 02-binding-and-composition/01-binding-vsa-tpr.md   binding problem, TPR, VSA capacity, fast weights, slot attention
├── paradigms.md · laws.md · maps/primary-sources.md · raw/
└── ai/   principles (CS1–CS12) · benchmarks (XB1–XB7) · dissociations (XD1–XD4) · mapping · spec (VSA-slot + smoke tests)
```

## Status

- **Phase A:** complete (v0.1).
- **Phase B:** complete (v0.1).

**Main point.** Every mature cognitive architecture separates a small buffered present from an activation-graded store. ACT-R's buffers are prior art for HPM slots.
