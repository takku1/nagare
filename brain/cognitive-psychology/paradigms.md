# Paradigms as task specifications

Each paradigm is written as a task that a computational system can run: what goes in, what is measured, and the benchmark result in humans or animals. "Signature" is the qualitative pattern a model must reproduce. All results [K] unless marked [V] (verified against `raw/`).

## Attention

| Paradigm | Input | Measure | Human signature |
|---|---|---|---|
| Stroop | colour word in an ink colour; task: name the ink | RT and errors: incongruent vs neutral vs congruent | large interference, small facilitation; reverse Stroop (reading) about none; interference shrinks after incongruent trials (conflict adaptation) |
| Flanker | central target with compatible or incompatible flankers | RT difference | 30–100 ms incompatibility cost; vanishes under high perceptual load |
| Attentional blink | RSVP at ~10 items/s, targets T1 and T2 at lag 1–8 | P(T2 correct given T1 correct) vs lag | dip at lags 2–5 (200–500 ms), lag-1 sparing; blink shrinks if the item after T1 is blank |
| PRP | two tasks, SOA 50–1000 ms | RT₂ vs SOA | slope −1 at short SOA, flat at long; difficulty of the second task's central stage adds at every SOA |
| Task switching | alternating or cued tasks on bivalent stimuli | switch cost, mixing cost, preparation effect | cost shrinks with preparation but leaves a residual; ABA inhibition |
| Stop-signal | go task, stop signal at a variable delay | P(respond \| stop) vs delay; SSRT | SSRT ≈ 200 ms; race-model independence |
| Visual search | target among $N$ distractors, feature or conjunction | RT slope vs $N$ | feature ≈ 0 ms/item; conjunction 20–30 ms/item present, about 2× absent |
| Partial report (Sperling 1960) | 3×4 letter array, tone cues a row after a delay | letters available | about 9 of 12 available at 0 s, falling to whole-report (~4) by ~1 s (iconic memory) |

## Working memory

| Paradigm | Input | Measure | Human signature |
|---|---|---|---|
| Change detection | 1–8 items, blank, probe | K (Cowan) | K ≈ 3–4, plateaus past 4 |
| Continuous report | items with continuous features; cue one; report it | guess rate, precision, swap rate | precision falls with set size; swaps rise |
| Retro-cue | cue during the delay naming the item to be tested | benefit vs no cue | large benefit; cued item protected from later interference |
| Brown–Peterson | trigram, distractor task 3–18 s, recall | recall vs delay and trial number | first trial ≈ no loss; loss builds with trials (PI); category switch releases it |
| Complex span | interleaved processing and storage | span | about 3–5; predicts fluid intelligence |
| n-back | stream; respond if it matches n back | d′ vs n | falls steeply from 1 to 3-back |
| Running span | list of unknown length; recall the last n | accuracy | below simple span; recency-weighted |
| Delayed match with distractors | sample, distractors from the same set, test | accuracy vs number of distractors | interference rises with distractor–sample similarity |

## Long-term memory

| Paradigm | Input | Measure | Human signature |
|---|---|---|---|
| Savings | learn a list to criterion, relearn after delay $t$ | $Q(t)$ | 58% at 19 min → 21% at 31 days [V] |
| Free recall | list of 10–40 items | serial-position curve, lag-CRP | primacy + recency; delay removes recency; contiguity with forward asymmetry |
| Serial recall | short list, recall in order | accuracy by position, transposition gradient | bowed curve; errors to adjacent positions; protrusions |
| A–B, A–C interference | learn pairs A–B, then A–C, test A–B | retroactive loss vs similarity | more loss with more similarity [V Müller & Pilzecker for RI] |
| Fan effect | facts linking concepts and locations | recognition RT vs fan | RT rises with fan |
| Spacing | repeated study with a variable gap; test after a retention interval | recall vs gap and interval | optimal gap ≈ 10–20% of the interval |
| DRM | lists of associates of an absent lure | false recall and recognition of the lure | near studied-item rates |

## Representation

| Paradigm | Input | Measure | Human signature |
|---|---|---|---|
| Mental rotation | two shapes at angle θ, same or mirror | RT vs θ | linear, about 60°/s |
| Category learning (Shepard, Hovland & Jenkins) | 8 stimuli on 3 binary dimensions, one of six type structures | errors to criterion | I < II < III ≈ IV ≈ V < VI |
| Prototype distortion | train on distortions, test on the unseen prototype | endorsement | the prototype is often classified best |
| Analogical transfer | source story, then target problem, ± hint | solution rate | low without a hint, high with one; improved by comparing two sources |
| Relational complexity | relations with 2, 3 or 4 arguments | accuracy | sharp drop above 4 arguments |

## Decision and learning

| Paradigm | Input | Measure | Human signature |
|---|---|---|---|
| Random-dot motion | coherence c, free response | P(correct), RT vs c | psychometric and chronometric curves fitted jointly by DDM |
| Hick | n equiprobable choices | RT vs n | linear in log₂ n |
| Blocking | A→US, then AB→US, test B | response to B | B learned little |
| Practice | the same task over many trials | RT vs trial | power or exponential decline |
| Consistent vs varied mapping search | target/distractor sets fixed or swapped | slope vs practice | CM slope → 0; VM stays serial |
| Learning set | many 2-choice discrimination problems | trial-2 accuracy vs problem number | rises to near 100% |
| Transfer (Thorndike–Woodworth) | train one estimation task, test variants | improvement on the untrained task | partial, proportional to shared elements [V] |
| Yerkes–Dodson | discrimination with punishment strength s at difficulty d | trials to criterion | intermediate optimum; it shifts lower with difficulty [V] |
