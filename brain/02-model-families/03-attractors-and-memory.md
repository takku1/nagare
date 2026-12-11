# Attractor and associative-memory models

How networks hold information. **Bottom line:** rev15's memory is *neutral* (information persists because nothing decays), not *attractor* (information persists because it is pulled back after perturbation). The biological literature says both exist and do different jobs. Rev15 §5.6 already asks which one the trained fabric uses ("trained memory type"). The most useful import here is the ring attractor with velocity-driven shifting, which is a biological precedent for E27.

## Classic Hopfield networks (1982) [LIT]

Symmetric weights $W=\frac1N\sum_\mu\xi^\mu\xi^{\mu\top}$, energy $E=-\frac12s^\top Ws$, stored patterns are fixed points. Capacity ≈ 0.14N patterns. Error-correcting: a corrupted cue falls into the nearest pattern.

## Complex-valued (phasor) Hopfield networks [K]

Units are unit phasors; weights $W_{ij}=\sum_\mu\xi_i^\mu\bar\xi_j^\mu$ store phase patterns (Noest 1988; later work by Aoyagi, and others). This is the closest attractor model to rev15's representation, and its Hebbian rule $z_i\bar z_j$ is the complex correlation used in M05.

**Contrast with rev15 binding.** FHRR superposition $z=\sum_k B_k\odot e^{\mathrm i\phi_k}$ is a *linear* (holographic) associative memory: retrieval is unbinding plus readout, there is no clean-up dynamics, and crosstalk grows with the number of pairs. A Hopfield-style clean-up stage is the standard VSA remedy (Plate 1995; Frady et al. 2018) [LIT]. [PROPOSAL] A learned clean-up step during $K_{\text{think}}$ is a direct test of whether attractor dynamics reduce the binding interference seen in joint training (E25: binding loses 0.11–0.18).

## Modern Hopfield networks (Krotov & Hopfield 2016; Ramsauer et al. 2021) [K]

Sharper energy functions give exponential capacity; the update $\xi^{\text{new}}=X\,\mathrm{softmax}(\beta X^\top\xi)$ is transformer attention. Relevance: the C-TF control is, in this sense, a one-step modern Hopfield retrieval. A fair comparison with a fast-weight / Hopfield memory is already planned (C-FW, rev15 §9.1).

## Continuous attractor networks [LIT]

A one- or two-dimensional manifold of fixed points (ring, plane, torus), held by translation-invariant connectivity. Head-direction cells, grid cells, oculomotor integrators and spatial working memory are the classic examples (review: Khona & Fiete 2022) [K]. Two properties matter:

- **Persistence with correction** off the manifold, neutrality along it.
- **Integration:** a velocity input shifts the bump along the manifold, so the network accumulates a sum of inputs.

## The fly head-direction ring: a biological operator-on-state [LIT]

In *Drosophila*, E-PG neurons in the ellipsoid body carry a single activity bump whose position tracks heading. Kim et al. 2017 (*Science*) showed ring-attractor dynamics with local excitation and broad inhibition [V]. The full central-complex connectome (Hulse et al. 2021, *eLife*) shows the motifs for holding heading by attractor dynamics and **rotating the bump by angular-velocity input** (P-EN neurons offset by one column) [V]. The source of global inhibition is still debated (ring neurons vs Δ7) [V].

**Why this matters for rev15.** E27 found that letting each token *rotate the held query* ($q\leftarrow q\odot e^{\mathrm i\psi[x_t]}$) is the first mechanism where phasor geometry beats its real-valued control. That is exactly what the fly ring does: a held representation is shifted by an operator signal, and shifts accumulate. Two lessons carry over:

1. **Commutativity.** Heading rotations commute (SO(2)), so a ring is enough. Rev15's tp_heldout needs *non-commuting* operators; the biological analogue is 2D or 3D orientation, which the brain handles with multiple coupled rings / toroidal codes (grid modules). Block rotations SO(4)ⁿ (rev15 §5.4) are the matching abstraction. See M01.
2. **Drift correction.** The ring holds against noise because off-manifold perturbations are pulled back. Rev15's query register under distractors has no such pull (drift 0.57–0.83, E24). See M01, M03.

## Integrators and the neutral-vs-attractor question

Rev15 at init is near-neutral in phase ($\sigma_{\max}\approx1.1$ over 10 steps) and contracting in modulus ($\sigma_{\min}\approx10^{-3}$) (§5.6). That is a ring-like structure *per unit*: phase is a neutral direction, modulus is attracting. Length failures (recall 120 → 240, E24) are consistent with phase drift along neutral directions accumulating; an attractor with a discrete set of stable phases (phase quantization) would trade capacity for robustness. [PROPOSAL] T-LIMIT (iv) should measure phase drift before tuning, as rev15 already specifies.

## Summary for design

| Idea | Rev15 action |
|---|---|
| clean-up attractor after unbind | test in $K_{\text{think}}$ against E25 interference (B10) |
| velocity-driven bump shift | precedent for operator action; extend to non-commuting groups (M01) |
| off-manifold correction | protect the query against distractors (M01) |
| neutral vs attractor memory | measure per §5.6 "trained memory type" before choosing |
