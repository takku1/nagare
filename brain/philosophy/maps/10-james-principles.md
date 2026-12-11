# 10 William James — *The Principles of Psychology* (1890), Vol. I: ch. 4, 9, 11, 15

Sources: `raw/core/10a-james-principles-vol1.txt` (Vol. I, which contains chapters 1–16, including all four target chapters), `raw/core/10b-james-principles-vol2.txt`. Habit and "plasticity" at line 4180–4291; the stream of thought at 9396; attention at 16034; the specious present at 24507–24531.

## Thesis

Mind is a continuous, selective **stream**, not a chain of discrete ideas. Habit is the plasticity of neural paths. Attention selects one of several possible objects. The present we experience is not a knife-edge but a short duration with a breadth of its own.

## Argument (reconstructed)

**Habit (ch. 4)**
1. `[E]` Living matter is plastic: weak enough to yield to an influence, strong enough not to yield all at once.
2. `[E]` "A path once traversed by a nerve-current might be expected to follow the law of most of the paths we know, and to be scooped out and made more permeable than before."
3. `[E]` So repetition makes action easier, more accurate, less fatiguing and less dependent on conscious attention.

**The stream of thought (ch. 9)**
4. `[E]` Five characters: thought is personal; always changing (no state recurs identically); sensibly continuous; it seems to deal with objects independent of itself; and it is selective.
5. `[E]` "Consciousness, then, does not appear to itself chopped up in bits." It flows. Images such as a "train" or "chain" misdescribe it.
6. `[E]` Each thought has a nucleus plus a **fringe**: a halo of felt relations and tendencies, such as a word on the tip of the tongue.
7. `[E]` The stream alternates resting places ("substantive parts") and flights ("transitive parts").

**Attention (ch. 11)**
8. `[E]` "It is the taking possession by the mind, in clear and vivid form, of one out of what seem several simultaneously possible objects or trains of thought. Focalization, concentration, of consciousness are of its essence."
9. `[E]` Attention has a limited span, and what we attend to shapes what we experience and learn.

**Time (ch. 15)**
10. `[E]` The only directly experienced time is the **specious present** (after E. R. Clay): "no knife-edge, but a saddle-back, with a certain breadth of its own on which we sit perched, and from which we look in two directions into time."
11. `[E]` Its breadth is a few seconds at most. Change and succession are perceived *within* it, not inferred across separate instants.

## Mechanism

| James | Computational counterpart |
|---|---|
| plasticity: yields, but not all at once | a learning rate between 0 and fast overwrite; **stability–plasticity** balance |
| path "scooped out" by use | use-dependent strengthening of connectivity (Hebb's rule, 59 years before Hebb) |
| stream: continuous, never repeating | continuous-state dynamics; trajectories in state space rather than discrete symbols; metastability |
| substantive vs transitive parts | quasi-stable states (attractor visits) and transitions between them |
| fringe | sub-threshold partial activation of associated items around the active one |
| attention: one of several, limited | selection with a bottleneck: a gate, and a capacity limit |
| specious present | a finite **temporal integration window**: how much recent history the current state carries |

## Modern descendants

Hebbian learning; the stability–plasticity dilemma; metastable brain dynamics (`../consciousness/03-dynamics/01` §6); global workspace (limited span, selection); temporal integration windows (Pöppel; `../consciousness/05-synthesis/03` §6); Husserl's retention–protention (in copyright, cited only).

## Bearing on Nagare / OIF

| Premise | In Nagare | Test | Status |
|---|---|---|---|
| 1–3: plasticity, use-dependent paths | fast synapses $S$ (within an episode) and $W$ (across episodes): two timescales of "scooping out" | retention vs write as separate properties (theory §4.2) | by design; [DEV] recall 120 → 240 = 1.000 |
| 5, 7: continuous stream, resting places and flights | continuous $z$ dynamics | **OIF K4** (metastability); visits to quasi-stable states during input-free steps | untested |
| 6: fringe | after retrieving value $v$, are values bound to related keys weakly active? | decode non-retrieved associates from $z$ at retrieval, above chance but below the retrieved item | untested |
| 8–9: attention selects, with limited span | the surprise gate selects what is written | **OIF G3** (bottleneck) and **P4** (relevance vs surprise) | gate selectivity measured [DEV]: opens 0.51 on pairs vs 0.33 on distractors |
| 10–11: specious present | how many recent inputs are linearly decodable from $z$ at once | **memory-capacity curve**: $MC(k) = r^2(u_{t-k}, \hat u_{t-k})$ from a linear readout of $z_t$, summed over $k$ (`../consciousness/03-dynamics/01` §9). The window's breadth is the "saddle-back" | untested; the after-query distractor failure suggests the *active* window is short |

James's specious present gives a precise reading of Stage 02: Nagare's **stored** history is long (λ near 1), but its **active** window, what $z$ carries, may be only a few steps. That is why retrieved content (active) is lost while written content (stored) survives. Measuring $MC(k)$ on $z$ would put a number on it.

## Out of reach

The "personal" character of thought (premise 4, first character) and the felt quality of the fringe as felt.

## Anchors

- "A path once traversed by a nerve-current might be expected to follow the law of most of the paths we know, and to be scooped out and made more permeable than before" (`raw/core/10a-james-principles-vol1.txt:4290-4292`)
- "Due to plasticity of neural matter. Produces ease of action." (`:204`, table of contents)
- "Consciousness, then, does not appear to itself chopped up in bits." (`:9396`)
- "Every one knows what attention is. It is the taking possession by the mind, in clear and vivid form, of one out of what seem several simultaneously possible objects or trains of thought. Focalization, concentration, of consciousness are of its essence." (`:16034-16037`)
- "what Mr. E. R. Clay has well called 'the _specious_ present.'" (`:24507-24508`)
- "the practically cognized present is no knife-edge, but a saddle-back, with a certain breadth of its own on which we sit perched, and from which we look in two directions into time." (`:24530-24532`)
