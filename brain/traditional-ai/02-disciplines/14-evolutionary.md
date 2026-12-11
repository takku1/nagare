# Evolutionary cognition → traditional AI

Source: `../../evolutionary/`. Spec: EL (elaboration ladder L0–L6).

## Translation table

| Concept | Traditional AI equivalent | Status |
|---|---|---|
| elaboration, not replacement (new control on old substrate) | frozen backbone + adapters / LoRA; Flamingo-style frozen LM with new cross-attention; progressive networks (Rusu et al. 2016) | exists |
| growing the brain | model growth: Net2Net (Chen et al. 2016), progressive stacking, depth/width upscaling | exists |
| modularity increases with scale | MoE; emergent modularity in large nets | partial |
| selection is phylogenetically early | routing / gating appear early in useful architectures | conceptual |
| pallium adds holding to older reflex + storage | adding recurrent or memory layers to a feedforward model | exists |
| evolutionary search | neuroevolution; NAS; evolutionary strategies (Salimans et al. 2017) | exists |
| naming by control function | ablation tables named by component | method |

## What mainstream AI already shows

- **Elaboration works.** Freezing a pretrained model and adding a small new module is the standard way to add a capability (vision to an LM, retrieval to an LM, tools to an LM) without destroying what exists.
- **Capability attribution** by ablation ladders is standard in architecture papers: each added component gets a row.

## Where it falls short

Ablation tables usually add components in arbitrary order and report one benchmark. The EL asks for a fixed battery at every rung and a **no-regression** check on earlier capacities, plus **attribution**: each capacity first appears at the rung that adds its mechanism. That is stricter than common practice and catches components that only help by adding parameters.

## Built conventionally: the EL as an HPT ablation ladder

| Rung | Conventional arm | Adds |
|---|---|---|
| L0 | small transformer with capped KV cache (or plain RNN) | reflex medium; no long storage |
| L1 | + Gated DeltaNet layer | storage S with delta write and surprise-scaled β |
| L2 | + RPB (local window / multi-rate SSM) | retention–protention |
| L3 | + K memory-slot tokens with latch gate and cleanup | holding with release |
| L4 | + VoH head + modulator split | value-driven entry, reset |
| L5 | + monitor head (occupancy, currency, reliability) | regulation |
| L6 | + complex-valued continuous slots | metric holding by shift |

Every rung uses the **same parameter budget** (pad lower rungs with extra MLP width), so gains are not just capacity. This is the conventional answer to the bitter-lesson objection.

## Benchmarks

Battery at every rung: NB1, DB1, B1 retro-cue, AB2, chain(k), LB1, PSY-R readouts. Pass criteria as in the brain/ spec:
- S2 no regression: rung n+1 ≥ rung n − 2% on earlier capacities, 3 seeds;
- S3 attribution: NB1 at D ≤ w first at L2, long D at L3; AB2 first rises at L4.
