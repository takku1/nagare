# Phase B: benchmarks for Nagare

Grouping and organization tests adapted to a token-stream medium on a ring graph. None is implemented yet.

## Priority 1: unity and grouping (does the medium make wholes?)

**GB1 Temporal proximity grouping.** The pure-distance-law analogue.
- **Input:** a token sequence in which inter-token gaps define two candidate groupings (gap ratio r = gap_b / gap_a).
- **Readout:** a probe for group membership on z; log-odds of grouping b vs a as a function of r.
- **Signature:** log-odds linear in (r − 1).
- **Tests:** GP3; a unity metric with a quantitative target.

**GB2 Cue additivity.**
- **Input:** as GB1, plus a feature-similarity cue that conflicts or agrees.
- **Readout:** grouping log-odds.
- **Signature:** additive in log-odds.
- **Tests:** GP3.

**GB3 Common fate.**
- **Input:** a subset of input channels co-varies in time; the rest are independent.
- **Readout:** the medium's state decomposes into a co-varying group, read by RSA or clustering of unit activity; is the group then held and recalled as one unit?
- **Signature:** the group is held as one chunk, with capacity counted in groups (see GB4).
- **Tests:** GP2, GP10.

**GB4 Groups as capacity units.**
- **Input:** change detection (`../cognitive-psychology/ai/benchmarks.md` B4) where items are pre-grouped by GB3 cues vs ungrouped.
- **Readout:** K measured in items vs in groups.
- **Signature:** K in groups ≈ constant; K in items rises with grouping.
- **Tests:** GP2; refines the HPM slot assumption.

**GB5 Contour on the ring.**
- **Input:** a path of locally "aligned" features (neighbour-consistent codes) embedded among random codes on ring positions.
- **Readout:** detection vs local inconsistency (the analogue of path angle).
- **Signature:** sharp falloff beyond a consistency threshold.
- **Tests:** GP4, whether local S works as an association field.

## Priority 2: dynamics of wholes

**GB6 Multistability.**
- **Input:** an ambiguous input supporting two organizations equally; long presentation.
- **Readout:** the decoded interpretation over time; dominance-duration distribution.
- **Signature:** alternation; gamma-like durations with CV ≈ 0.4–0.6; Levelt-like dependence on cue strength.
- **Tests:** GP6. Separates "stuck latch" from "noise-driven flicker" from adaptation-driven release.

**GB7 Insight/impasse.**
- **Input:** a task with a misleading easy representation and a correct recoding (e.g. a parity rule hidden behind surface features); track learning.
- **Readout:** the accuracy trajectory (step vs ramp); an abrupt representational change measured by RSA on z before and after.
- **Signature:** a step change with a matching representational jump.
- **Tests:** GP7, the commitment and reorganization regime.

**GB8 Einstellung.**
- **Input:** a block of problems solvable by procedure P, then problems where a shortcut Q works, then extinction problems where only Q works.
- **Readout:** P use on the shortcut problems; failure on extinction.
- **Signature:** set effect; release when progress stalls, if any release exists.
- **Tests:** GP8, the release γ.

## Priority 3: relations and correspondence

**GB9 Transposition.**
- **Input:** train "choose the higher of two values"; test on shifted pairs at increasing distance.
- **Readout:** relational vs absolute choice.
- **Signature:** relational near the trained pair, decaying with distance.
- **Tests:** GP9.

**GB10 RSA isomorphism.**
- **Input:** any task with known structure (binding, chain(k)).
- **Readout:** Spearman ρ between the dissimilarity matrices of z and of the task.
- **Signature:** rises with competence; drops under lesion.
- **Tests:** GP11; a new OIF metric.

**GB11 Goal-bound holding.**
- **Input:** interrupted vs completed subtasks; a later probe.
- **Readout:** accessibility of the subtask content; spontaneous resumption.
- **Signature:** resumption of interrupted subtasks.
- **Tests:** GP12, relevance from unfinished goals (hypothesis only).

## Order of implementation

GB1 and GB3 first (cheap, and they define $U$ operationally), then GB4 (connects to the HPM slots), then GB6 and GB7.
