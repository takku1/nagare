# Working memory: models, capacity, maintenance

Working memory (WM) is the small amount of information kept available for ongoing processing. "Short-term memory" usually means pure retention; "working memory" adds processing at the same time.

## 1. Structural models

| Model | Structure | Signature evidence |
|---|---|---|
| Atkinson & Shiffrin (1968) | sensory register → short-term store → long-term store; rehearsal moves items | serial-position curve (`03-long-term-memory`) |
| Baddeley & Hitch (1974); Baddeley (2000) | central executive + phonological loop + visuospatial sketchpad + episodic buffer | dual-task selectivity; phonological similarity; word length; articulatory suppression |
| Cowan (1999; 2001) | embedded processes: activated long-term memory ⊃ focus of attention (~4 chunks) | capacity ≈ 4 when rehearsal and chunking are blocked |
| Oberauer (2002; 2009) | activated LTM ⊃ region of direct access (~4 bindings) ⊃ focus of attention (1 item) | object-switch costs in updating; a single item privileged for processing |

**Phonological loop effects** [K]:
- **Phonological similarity:** similar-sounding items are recalled worse.
- **Word length** (Baddeley, Thomson & Buchanan 1975): span ≈ what can be articulated in about 2 s.
- **Articulatory suppression:** repeating "the" removes both effects for visual input.

## 2. Capacity

- **Miller (1956):** "7 ± 2" for span, but chunking made the number unstable. His deeper point was the *chunk* as the unit. [K]
- **Cowan (2001):** about **3–5 chunks** when rehearsal and grouping are prevented. [K]
- **Luck & Vogel (1997):** change detection gives K ≈ 3–4 objects, whether each object has one feature or four. This suggests object-based storage [K]; later work found feature load matters (Wheeler & Treisman 2002; Oberauer & Eichenberger 2013). [DEBATED]

### Slots vs resources [DEBATED, central]

| Model | Claim | Signature |
|---|---|---|
| Discrete slots (+ averaging) (Zhang & Luck 2008) | about 3–4 slots; items beyond capacity are not stored (pure guesses) | the guess rate $g$ rises past K, precision $\kappa$ plateaus |
| Continuous resource (Wilken & Ma 2004; Bays & Husain 2008) | one resource spread over all items; precision falls as a power law in set size | $\kappa \propto N^{-\alpha}$, no hard limit |
| Variable precision (van den Berg et al. 2012) | precision varies randomly across items and trials (gamma-distributed) | best fit to the full error distributions in model comparisons |
| Interference model (Oberauer & Lin 2017) | capacity limits come from interference between bindings, not a resource | set-size and similarity effects from one mechanism |

Current consensus: precision is graded and variable; whether there is also a hard item limit remains open. Binding errors (swaps) are a large share of the apparent "guesses" (Bays et al. 2009). [K]

## 3. Maintenance mechanisms

| Mechanism | Evidence | Status |
|---|---|---|
| **Persistent activity** | delay-period firing in prefrontal and parietal cortex (Fuster & Alexander 1971; Funahashi et al. 1989); bump-attractor models (Compte et al. 2000) | classic [K] |
| **Activity-silent storage** | synaptic facilitation holds items without spiking (Mongillo, Barak & Tsodyks 2008). Unattended items are not decodable but can be reactivated by TMS (Rose et al. 2016) or by an impulse "ping" (Wolff et al. 2017) | strong evidence, interpretation [DEBATED] (Schneegans & Bays 2017) |
| **Attentional refreshing** | time-based resource sharing (Barrouillet & Camos 2004; 2015): recall declines with *cognitive load*, the share of time attention is captured during the delay | [K] |
| **Articulatory rehearsal** | for verbal material; suppression removes it | [K] |

**Retro-cues** (Griffin & Nobre 2003; Landman et al. 2003). A cue *after* encoding, saying which item will be tested, improves its recall. Uncued items are not completely lost. The cued item is moved into a privileged state: protected from interference, more precise, and less vulnerable to perceptual interference (Souza & Oberauer 2016 review). [K]

**Priority states.** Content can sit in WM in at least two states: an *attended or active* state, which drives behaviour and is decodable, and an *accessory or latent* state, which is held but not decodable and can be brought back (Olivers et al. 2011; Stokes 2015). [K, interpretation DEBATED]

## 4. Forgetting in WM: decay or interference?

**Brown–Peterson** (Brown 1958; Peterson & Peterson 1959). A trigram is recalled worse after 3–18 s of counting backwards, which was first read as decay.

**Keppel & Underwood (1962):** on the *first* trial there is almost no forgetting even at 18 s. The loss builds up across trials, so it is **proactive interference**.

**Release from PI** (Wickens 1970): switching category restores performance.

**Waugh & Norman (1965):** the number of interpolated items matters more than elapsed time.

**Lewandowsky, Oberauer & Brown (2009):** no evidence for time-based decay in verbal STM once rehearsal and distraction are controlled.

**Principle:** short-term forgetting is mostly **interference by similar content**, not decay with time. [K; decay is not fully excluded for visual WM, DEBATED]

**SOB-CS** (Oberauer et al. 2012). Items are bound to contexts in a distributed weight matrix by Hebbian learning. Distractors are encoded too, interfering by superposition. Free time is used to *remove* distractor bindings. The model predicts that WM depends on how much distraction is encoded, not on how long distraction lasts. [K]

## 5. Measures and paradigms

- **Simple span:** digit and letter span, forward and backward.
- **Complex span** (Daneman & Carpenter 1980): process a sentence or equation, then store an item; the strongest predictor of fluid intelligence ($r \approx .5$–.6 at the latent level; Kane et al. 2004). [K]
- **n-back:** continuous updating; correlates only modestly with complex span (Kane et al. 2007). [K]
- **Change detection** (Luck & Vogel 1997) → K; **continuous report** → mixture-model parameters.
- **Running span:** report the last n of a list of unknown length; this measures updating.

## 6. Extraordinary span via LTM

Subject S.F. (Ericsson, Chase & Faloon 1980) raised digit span from about 7 to about 80 with ~230 hours of practice. He chunked digits as running times and built retrieval structures in long-term memory. Letter span did not improve. Such skill uses **long-term working memory** (Ericsson & Kintsch 1995): retrieval cues held in WM point to stored structures in LTM. [K]

## Summary of principles

1. Capacity is about 4 chunks when rehearsal and chunking are blocked.
2. Precision is graded; binding errors are a major failure mode.
3. At least two maintenance states exist: active (decodable, attended) and latent (activity-silent, reactivatable).
4. Forgetting over seconds comes mainly from interference by similar content, not decay.
5. Retro-cues move an item into a protected, privileged state.
6. Effective capacity can be extended through LTM retrieval structures (chunking, skilled memory).
