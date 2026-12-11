# Phase B: benchmarks for Nagare

Each benchmark comes from a human paradigm (`../paradigms.md`), written for a token-stream medium like `nagare/rdm/tasks.py`. Every one specifies:
- **Input:** what the medium sees;
- **Readout:** what is measured, including probes on z and S where it helps;
- **Human signature:** what to compare against;
- **Tests:** which claim it bears on.

Priority 1 benchmarks directly target the Stage 02 problem. None of these is implemented yet.

## Priority 1: holding

**B1 Retro-cue hold.** The direct analogue of the failing distractor-order test (G4).
- **Input:** study K key–value pairs → retro-cue naming one key → D same-set distractor tokens → probe.
- **Readout:** accuracy on the cued vs an uncued item; no-report probes for the cued value on z and on S at every delay step; the hold-criterion terms (HP-D Def. 1) by autograd.
- **Human signature:** large retro-cue benefit; cued item protected from later distractors; uncued items degraded but not gone.
- **Tests:** CP5, H1/H3, P3; the Stage 02 arm (HP-D §6.2).

**B2 Delayed match with similarity sweep.**
- **Input:** sample → D distractors whose similarity to the sample is set by a parameter σ → match/non-match probe.
- **Readout:** accuracy vs D and σ.
- **Human signature:** loss grows with similarity more than with D.
- **Tests:** CP3; P1 (σ = 1 is the worst case); separates interference from decay.

**B3 Brown–Peterson PI build-up and release.**
- **Input:** a sequence of trials in one episode, each item → distractor → recall; switch category on trial 5.
- **Readout:** accuracy per trial.
- **Human signature:** first trial near perfect, decline over trials, recovery at the switch.
- **Tests:** whether S-write interference produces PI; whether relevance can isolate trials.

**B4 Change detection and continuous report.**
- **Input:** N items (set size 1–8) → delay → probe one item (change/no change, or report its value).
- **Readout:** Cowan's K; mixture-model guess rate, precision and swap rate.
- **Human signature:** K ≈ 3–4; precision falls with N; swaps rise.
- **Tests:** CP2 (graded present); slots vs resources for the HPM; binding errors as swaps.

**B5 Attentional blink.**
- **Input:** a rapid token stream with two marked targets at lag 1–8.
- **Readout:** P(T2 \| T1) vs lag.
- **Human signature:** dip at lags 2–5, lag-1 sparing.
- **Tests:** CP6. The predicted blink length equals the load duration τ.

## Priority 2: control and order

**B6 Serial recall with lag-CRP.**
- **Input:** a list of L items → recall cue → output in order (serial) or any order (free).
- **Readout:** serial-position curve, transposition gradient, lag-CRP.
- **Human signature:** primacy and recency; adjacent transpositions; forward-asymmetric contiguity.
- **Tests:** CP12, i.e. whether slow units become a context code.

**B7 Stroop-like conflict.**
- **Input:** two input features on separate pathways, one trained 10× more; a task cue selects which to report.
- **Readout:** RT (think steps to a confident readout) and errors on congruent, neutral and incongruent trials; conflict-adaptation sequence effects.
- **Human signature:** asymmetric interference; adaptation after incongruent trials.
- **Tests:** CP9, i.e. a conflict monitor in H5.

**B8 Cued task switching.**
- **Input:** a task cue (A or B) + bivalent stimulus; switch vs repeat; cue–stimulus interval varied.
- **Readout:** switch cost vs preparation time; ABA vs CBA cost.
- **Human signature:** residual switch cost; backward inhibition.
- **Tests:** CP10, release (γ).

**B9 Evidence accumulation.**
- **Input:** noisy evidence tokens with coherence c; the medium may answer at any step.
- **Readout:** psychometric and chronometric curves; DDM fit (v, a, z, T_er).
- **Human signature:** joint fit; a speed–accuracy tradeoff under a deadline cue.
- **Tests:** CP14, the commitment regime.

## Priority 3: learning (the S write)

**B10 Blocking.**
- **Input:** cue A → outcome (phase 1); A+B → outcome (phase 2); test B.
- **Readout:** the response to B; the S weight on B.
- **Human signature:** B learned little.
- **Tests:** CP13, i.e. whether the RDM-01 delta write uses shared error.

**B11 Spacing and testing in S.**
- **Input:** the same pair repeated with gap g; test after retention interval R.
- **Readout:** recall vs g/R.
- **Human signature:** optimal g ≈ 0.1–0.2 R.
- **Tests:** CP16; the retention λ vs write η schedule.

**B12 Shepard–Hovland–Jenkins types.**
- **Input:** the 8 stimuli with category feedback, one task per type.
- **Readout:** errors to criterion.
- **Human signature:** I < II < III–V < VI.
- **Tests:** CP17; inductive bias of the medium.

**B13 Practice curve.**
- **Input:** the same mapping over many trials.
- **Readout:** think steps to answer vs trial; power vs exponential fit; z vs S decodability over training.
- **Human signature:** diminishing returns; a move from computing to retrieving.
- **Tests:** CP15.

## Order of implementation

1. B1, B2: one generator with a similarity parameter; reuses the binding task.
2. B4.
3. B5.
4. B10.
5. The rest.

B1 and B2 decide whether the Stage 02 arm works and why.
