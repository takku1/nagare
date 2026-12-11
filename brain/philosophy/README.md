# Philosophy — Raw Corpus and Argument Maps

Public-domain primary texts on mind, perception, memory and self. Each core work is distilled into an **argument map** that pulls out its logic, tags each premise by type, reconstructs the mechanism it implies, and names the test (from `docs/archive/2026-12-11-pre-core-nagare/Nagare-Organizational-Indicators-Framework.md`, "OIF") that bears on that premise.

Companion corpora: `../consciousness/` (modern science and math) and `../` (neuroscience reference).

## Layout

```
philosophy/
├── README.md          this file
├── MANIFEST.md        every raw file: edition, source URL, size, SHA-256 prefix, public-domain basis
├── synthesis.md       cross-map: recurring mechanisms, testable premises ranked, what stays out of reach
├── maps/              one argument map per core work (12)
└── raw/
    ├── core/          the 12-work canon, 15 files, exactly as downloaded
    └── extended/      13 further works, raw only (no maps yet)
```

## Map template

Each file in `maps/` has the same sections:

1. **Thesis**: one or two lines.
2. **Argument**: numbered premises and conclusion. Tags: `[C]` conceptual (settled by analysis, not data), `[E]` empirical (data could bear on it), `[D]` definitional or methodological.
3. **Mechanism**: the argument restated as a computational claim, with a formal sketch where one is honest.
4. **Modern descendants**: where the idea lives now (links into `../consciousness/`).
5. **Bearing on Nagare / OIF**: for each `[E]` premise, the test, the prediction, and what a result would and would not show.
6. **Out of reach**: what no experiment on an artificial medium can settle.
7. **Anchors**: short quotes checked against the raw file, cited as `raw/core/<file>:<line>`.

## Rules

- **Quotes are verified.** Every quote in a map was matched against the raw text at the cited line. OCR texts (Internet Archive) keep their spacing and errors; quotes normalize spacing only.
- **Reconstruction is interpretation.** The Argument and Mechanism sections are my reconstruction in modern terms, not the author's words. Where a reading is contested, the map says so.
- **No consciousness claims.** A Nagare result can bear on a premise about mechanism (association, holding, unity of processing). It cannot bear on premises about experience as such.
- **Copyright.** Only texts in the US public domain are stored (published before 1931, or with a public-domain translation). Copyrighted modern works (Nagel, Chalmers, Block, Brentano and Husserl in English translation) are cited, never downloaded.
