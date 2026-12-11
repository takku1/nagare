# Project Status

- **Current Phase:** Nagare, the Reflexive Dynamical Medium (RDM) program. Core development on dev seeds 100–102; confirmation not yet frozen. Theory `docs/current/Nagare-RDM-Theory.md` (§4.0), report `docs/current/Nagare-Core-Report.md`, code `nagare/`.
- **Active Focus:** make the core win across the board against matched baselines and industry benchmarks.
  1. **Previous reference arm N1s at N = 128** (superseded by N5k, item 3) passes G1–G4 on 3 of 3 dev seeds (held-out composition 0.58–0.81). Gated DeltaNet (1 layer, matched state) is perfect on selection and release with no teacher, but weaker on held-out composition (0.23–0.47).
  2. **Benchmarks (dev, seed 100):** on S3 word problems GRU/LSTM score 1.00 to length 256 and N1s is at chance. On MQAR, Transformer and 2-layer DeltaNet score 1.00 and N1s 0.10–0.15. S5 is at chance for every model at this budget.
  3. **[DEV] N5 leads or ties everywhere so far:** S3 1.00 to length 256 (ties GRU), MQAR 1.00 (ties Transformer and 2-layer DeltaNet), joint task selection 1.00, reselection 1.00 / 0.00, held-out composition 0.95–1.00 on 3 seeds (DeltaNet 0.23–0.47). Replicated on 3 seeds: S3 1.00 at length 1,024, MQAR 1.00. **N5k (N1s + input key + input-gated plasticity; earlier mislabelled key-only; the true key-only arm N1k gives S3 1.00, MQAR 0.97–0.98, held-out 0.81–0.95, so the key causes most of the gain and input-gated plasticity adds the rest) is the new reference arm:** joint task held-out 0.96–1.00, S3 1.00 at length 1,024 and MQAR 1.00, all on seeds 100–102. A5 is at chance for every model. Harder MQAR (32 pairs, length 256): Transformer 1.00, N5k 0.90, N1k 0.11, 2-layer DeltaNet 0.002, so recall capacity is the gap to close next. Without the teacher, N5 keeps selection and release but held-out composition falls to 0.41–0.68 (DeltaNet 0.23–0.47), so teacher fairness is the open comparison issue (theory §4.0).
  4. **New math tested** (`rdm/core.py`; N4 small effect, N5r none, N6 solves S3 but trails on composition, A5 unlearnable for all):
     - N4: input-gated write rate and retention.
     - N5r: random constant-degree graph.
     - N5k: input key + input-gated plasticity (N4 + key); N1k: input key only.
     - N5: all three of the above.
     - N6 / N6s: bilinear state × input transition plus a separate read gate, from derivation D5 (recommit makes length generalization a finite table).
     - A `noteach` schedule tests teacher removal.
  5. **Recall capacity (open problems P1, theory D6â€“D7):** degree sweep, write vs retention split, and the sparse-key arm N7 (dentate-gyrus / mushroom-body sparse coding, capacity $P\le N/a$) are running on MQAR 32 pairs, plus the RLS-write factorial (N8, N8s; theory D8). D7's $P\le N/a$ was corrected to an expected-load heuristic with an interior optimum (external review). Agenda: `docs/current/Nagare-Open-Problems.md` (P1–P14). Refactor plan R1/R3 applied (`docs/current/refactor-plan.md` §6); R2/R4–R6 wait for the runs.
  6. Then: DeltaNet + recommit control (does the composition lead belong to the medium?), confirmation protocol (power, Holm, transplant as primary endpoint), freeze on approval, run seeds 200+.
- **Architecture Summary:** One sparse medium: activity z on N scalar units and fast synapses S on a constant-degree graph. Each step the synapses predict the input drive and a normalized delta rule writes the error into S. A designated now-key pattern holds one item: a learned gate closes its read and overwrites it exactly, and with symbol recommit it stores the value code the readout predicts. All arms are flags on one class, `Nagare` in `rdm/core.py`, tested for parity against the dense reference `rdm/medium.py`.
- **Key Decisions:**
  - 2026-12-11: repo cleaned to the current core. Pre-core docs, the DFO track, the UCA reports and medium-era experiments are archived. The old STATUS decision log is in `docs/archive/2026-12-11-pre-core-nagare/STATUS-before-cleanup.md`.
  - 2026-12-11: benchmark harness `bench/` (group word problems, MQAR) with GRU, LSTM, Gated DeltaNet and Transformer baselines. Model init is seeded in every harness.
  - 2026-12-10/11: N1s (soft gate + symbol recommit) replaces N1 as the reference arm. Capacity (N = 128) removed the selection-versus-composition competition seen at N = 64.
  - Refuted or unsupported on dev: binary latch (N2), gate delay lines, write protection, longer training, and joint-training schedules (these trade composition against selection).
- **Deprecated/Legacy:**
  - RDM-02 populations and DFO gates: paused, because their native runs gave nothing over A2.
  - Surprise gates, tags, leak and latch: removed from the core with measured reasons.
  - UCA, LDGN, MTN: succeeded by Nagare. All of these are in `archive/` and `docs/archive/`.
  - `brain/` stays as the sourced neuroscience reference cited by the theory.
- **Last Updated:** 2026-12-11
