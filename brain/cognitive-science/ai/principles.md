# Phase B: computational principles from cognitive science

| # | Principle | Evidence | Consequence for the design |
|---|---|---|---|
| CS1 | **State claims at the right Marr level** | Marr | HP-D is computational and algorithmic; RDM-01 is implementational. Keep the levels separate in claims |
| CS2 | **Systematicity is the benchmark of composition** | Fodor & Pylyshyn; SCAN; COGS | a systematicity benchmark family over held content, linked to chain(k) and P4 |
| CS3 | **Outer-product memories are tensor product representations** | Smolensky; fast weights | RDM-01's S is a TPR. Its crosstalk follows the superposition law (P1). This explains its capacity limits without new theory |
| CS4 | **VSA capacity N ≈ d / log M** | Plate; Frady et al. | gives a quantitative capacity prediction for S at N = 64 units: the number of decodable pairs under load |
| CS5 | **Cleanup attractors discretize noisy retrieval** | VSA cleanup; Spaun | the slot's entry should pass through cleanup (attractor) so held content is discrete and protected; this connects the latch to an attractor (as in CC1 and DFT) |
| CS6 | **Every mature architecture separates a small buffered present from a large activation-graded store** | ACT-R, Soar, GWT, Spaun, the Common Model | strong convergent support for storage vs presence from engineering cognitive science |
| CS7 | **Buffer entry is explicit and requested** | ACT-R retrieval requests; productions | the HPM's entry gate e matches ACT-R's request mechanism; ρ ↔ production utility |
| CS8 | **Base-level activation (power-law decay + practice) governs storage access** | ACT-R | storage retrieval should show power-law forgetting; a test for S |
| CS9 | **Broadcast is non-linear ignition** | GNW | availability (H2) may be all-or-none: test for bimodality of downstream use |
| CS10 | **Slots competing for input give object-centric representations** | slot attention | an implementation option for the HPM entry stage (organization before entry, linking to Gestalt GP2) |
| CS11 | **Composition depth decays multiplicatively** | Dziri et al. | the same as P4's chain(k) decay. The fix is per-step reliability (ρ near 1, cleanup), not just scale |
| CS12 | **Compositional generalization must be trained or built in** | MLC | the curriculum (developmental C5) must include systematic splits, not i.i.d. data only |
