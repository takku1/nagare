# Philosophy of mind → traditional AI

Source: `../../philosophy/` (12 argument maps, synthesis). The synthesis reduces the canon to six mechanisms, M1–M6.

## The six mechanisms in ML

| # | Mechanism (philosophy/synthesis.md) | Modern form | Traditional AI implementation |
|---|---|---|---|
| M1 | association by contiguity, refined by prediction (Locke, Hume, James) | Hebb → delta rule | linear attention (Hebbian) → DeltaNet (delta); next-token prediction itself |
| M2 | holding the earlier while the later arrives (Kant's reproduction, James's specious present, Bergson) | working memory; temporal window | recurrent state; KV cache (as lookup); slots in the HPT |
| M3 | unity: one system relating all contents (Aristotle, Descartes, Kant, James) | integration; global availability | residual stream as shared bus; workspace broadcast |
| M4 | the mind's primary object is its own state (Spinoza, Locke's reflection) | interoception; higher-order monitoring | self-state features; confidence heads; the monitor |
| M5 | no central self; the "I" attributed after the fact (Hume, Nietzsche, Russell) | illusionism; no-homunculus architectures | there is no controller module in a transformer; LLM "self" talk is generated content |
| M6 | perception is selection or inference (Plato, Kant, Bergson, Leibniz) | predictive processing; attention as precision | generative models; attention; posterior inference (VAEs, diffusion) |

## The convergence the synthesis found, in ML terms

Kant, James and Bergson each describe the capacity RDM-01 lacked at the time: **holding earlier parts while later parts arrive, and memory becoming effective only by entering present activity.** In ML:

- A transformer has Locke's and Hume's memory (association, perfectly stored in the KV cache).
- Whether it has Kant's reproduction is exactly the storage-vs-presence question of `../01-core/01-bounded-present-in-ml.md`. In a full context it can *look up* the earlier parts; it does not need to *hold* them. With a bounded cache or a recurrent core, the question becomes real.
- Bergson's "memory enters present activity" is retrieval feeding the residual stream (RAG into context), which LLM systems do constantly.

## Limits of mechanism, in ML

The synthesis keeps two arguments as marking the limit of mechanism: Leibniz's mill and Descartes's conceivability argument. They apply to any conventional AI unchanged: inspecting weights and activations shows mechanism, never experience. This directory, like brain/, makes no claim past that line.

## What a conventional build takes from philosophy

- **M5 as a design constraint.** No homunculus: the monitor is a variable inside the system that regulates gates, not a module that "watches". In the HPT it is a small head whose outputs are inputs to entry and release.
- **M6 as the training objective.** Perception as inference is already how LLMs are trained.
- **M2 as the test.** The single philosophical claim with a direct benchmark: hold the earlier while the later arrives, under a bounded memory, with the lookup route removed.
