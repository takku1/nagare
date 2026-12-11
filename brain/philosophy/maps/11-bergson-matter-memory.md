# 11 Bergson — *Matter and Memory* (1896; trans. Paul & Palmer 1911), ch. 1–3

Source: `raw/core/11-bergson-matter-memory-1911.txt` (OCR). The two forms of memory at line 4417; "perception is master of space in the exact measure in which action is master of time" at 1706; pure perception and pure memory at 3738.

## Thesis

Perception is not a picture of the world but a **selection** of what the body can act on. There are two kinds of memory: **habit-memory**, a motor mechanism built by repetition, and **pure (recollection) memory**, which records each event once with its date and place. Actual perception is always shot through with memory.

## Argument (reconstructed)

**Perception as selection (ch. 1)**
1. `[E]` The brain does not manufacture representations. It is a centre of action that receives movements and returns movements.
2. `[E]` What we perceive is the part of the world that bears on our possible actions; the rest passes through unperceived. "Perception is master of space in the exact measure in which action is master of time."
3. `[C]` So perception subtracts from the world rather than adding a copy of it.

**Two memories (ch. 2)**
4. `[E]` Learning a lesson by repetition produces **habit-memory**: each repetition makes the words "more and more linked together"; the result is a motor mechanism, acted rather than represented, with no date.
5. `[E]` Each separate reading of the lesson is also remembered as a unique event, with its date and circumstances: **pure memory**, recorded at once, not strengthened by repetition.
6. `[C]` The two differ in kind, not degree.
7. `[E]` Brain lesions (aphasias, apraxias) disturb the motor mechanisms through which memories are actualized rather than destroying the memories themselves.

**Interpenetration and duration (ch. 3)**
8. `[E]` Pure perception and pure memory are limits. Real perception is always mixed with memory, which fills it in; memory becomes actual only by entering a present perception.
9. `[C]` The present is not an instant but a duration that contracts many moments of the past into one sensation.

## Mechanism

| Bergson | Computational counterpart |
|---|---|
| perception as action-relevant filtering | gating by task relevance and affordance; enactive selection |
| habit-memory: repetition, motor, undated | slow, gradient-trained parameters; procedural memory |
| pure memory: one-shot, dated | fast one-shot storage (episodic, hippocampal); fast weights |
| differ in kind | two separate mechanisms with a double dissociation |
| lesions block actualization, not storage | retrieval failure vs storage failure: the trace persists but cannot be expressed |
| memory enters perception | priors fill in input (PP); retrieved content shapes current processing |
| duration contracts the past | temporal integration window |

## Modern descendants

Procedural vs episodic memory (Squire, Tulving); complementary learning systems; perception–action coupling and enactivism (`../consciousness/01-theories/06` §5); retrieval-failure vs storage-failure accounts of amnesia; predictive perception.

## Bearing on Nagare / OIF

Nagare implements Bergson's split literally: $W$ is trained by repetition across episodes (habit-memory), and $S$ is written once within an episode (pure memory).

| Premise | Test | Prediction | Status |
|---|---|---|---|
| 4–6: two memories differ in kind | **double dissociation.** `freeze_S` (OIF C1) should abolish one-shot recall while sparing trained, history-free mappings. Lesioning or re-randomizing $W$ should abolish trained mappings while sparing the *storage* step of one-shot writes | the dissociation holds if the two lesions knock out different tasks | half run: A0 (no $S$) cannot bind [DEV]; the $W$ lesion is untested |
| 7: lesions block actualization, not storage | after a sequence, lesion part of the retrieval path (the edges used to read $S$ out) but leave $S$ intact. Then restore the edges: does recall return? | storage survives; expression fails, then recovers | untested; cheap with the lesion hook (OIF §8) |
| 2: perception selects by possible action | **OIF P4** (relevance gating) | the write gate should follow what the query will need, not raw surprise | open; this is Stage 02 remedy (c) |
| 8: memory enters perception | retrieved content changes how the next input is processed | after retrieval, the response to an ambiguous input shifts toward the retrieved item | untested |

## Out of reach

Bergson's metaphysics of *durée* and his claim that memory is not stored in the brain at all (he means the brain only selects and actualizes). In Nagare, storage is plainly physical ($S$), so on that point the model takes the opposite side by construction.

## Anchors

- "this law : perception is master of space in the exact measure in which action is master of time." (`raw/core/11-bergson-matter-memory-1911.txt:1706-1707`)
- "I. The two forms of memory. — I study a lesson, and in order to learn it by heart I read it a first time … At each repetition there is progress ; the words are more and more linked together" (`:4417-4422`)
- "habit-memory" (`:4811`); "pure perception and pure memory, are simple" (`:3738`)
