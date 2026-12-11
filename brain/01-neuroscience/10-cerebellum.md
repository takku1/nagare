# Cerebellum

## What it is

The "little brain" at the back of the hindbrain: ~10% of brain volume but ~69 billion neurons, about 80% of all neurons (Azevedo et al. 2009). Its cortex is a highly regular crystalline circuit repeated across the whole structure.

## Circuit

```
Mossy fibres (from pons, spinal cord, vestibular) ──► Granule cells (~50 billion+)
Granule cells ──parallel fibres──► Purkinje cells (~15 million; each gets ~100,000–200,000 parallel-fibre synapses)
Inferior olive ──climbing fibre (one per Purkinje cell, ~hundreds of synapses)──► Purkinje cell
Purkinje cells (GABA) ──► deep cerebellar nuclei ──► thalamus → cortex; brainstem; red nucleus
Interneurons: Golgi (feedback to granule layer), basket and stellate (inhibit Purkinje)
```

## How it works: the Marr–Albus–Ito theory [LIT]

1. **Expansion recoding.** A few mossy-fibre inputs fan out to an enormous number of granule cells, producing a sparse, high-dimensional representation of context (like a random-feature or kernel expansion).
2. **Readout.** Each Purkinje cell sums parallel-fibre input: a linear readout of that expansion.
3. **Error signal.** The climbing fibre fires a complex spike when something goes wrong (a movement error, an unexpected sensory event).
4. **Learning.** Parallel-fibre synapses active just before a climbing-fibre spike are depressed (LTD; Ito). Over trials the Purkinje cell learns to predict and pre-empt the error.

This is **supervised, error-driven learning**: close to a perceptron or the delta rule, with the inferior olive supplying the teaching signal (Marr 1969; Albus 1971; Ito 1980s). Other plasticity sites (LTP at parallel fibres, plasticity in the deep nuclei) also contribute.

## What it computes

- **Motor coordination and timing:** smooth, accurate, well-timed movements; damage causes ataxia, intention tremor, dysmetria.
- **Adaptation:** vestibulo-ocular reflex gain adaptation, prism adaptation, saccade adaptation.
- **Classical conditioning of timed responses:** eyeblink conditioning, with the response timed to the expected air-puff.
- **Forward models:** predicting the sensory consequences of one's own movements (why you cannot tickle yourself; Blakemore, Wolpert & Frith) [LIT].
- **Cognition and emotion:** cerebellar loops with prefrontal and parietal cortex; cerebellar damage can cause the cerebellar cognitive affective syndrome (Schmahmann). The general idea: the cerebellum learns fast predictive models for any cortical loop.

## Modeling notes

- Perceptron / adaptive filter models of the Purkinje cell (Dean, Porrill et al.).
- Liquid-state / reservoir view of the granular layer (time-varying basis functions for timing; Medina & Mauk).
- Forward and inverse internal models in motor control (Wolpert, Miall & Kawato 1998; `03-math-models/12-bayesian-and-predictive.md`).
- In ML terms: a huge random expansion followed by a supervised linear readout, trained by an external error signal.
