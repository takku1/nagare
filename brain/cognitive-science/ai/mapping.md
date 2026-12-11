# Phase B: mapping to the Held Present claims

| Claim | Verdict | Evidence | Consequence |
|---|---|---|---|
| **Storage vs presence** | **strongly supports (engineering convergence)** | ACT-R buffers vs declarative memory; Soar; GWT; Spaun; the Common Model | every successful general architecture has made this split independently |
| **HPM slots** | supports; has a precedent | ACT-R buffers (1 chunk each, entered by request, persisting until changed) | cite ACT-R as prior art. HPM's additions: a learned relevance ρ for entry, explicit release, and an occupancy and currency monitor |
| **P1 superposition bound** | **generalizes** | the VSA/TPR capacity law N ≈ d / log M | P1 is an instance of the known superposition-crosstalk law. Cite Plate and Frady et al. |
| **P4 composition** | supports | depth decay p^k (Dziri et al.) | P4 is the held-memory version of a general composition-depth law |
| **S in RDM-01** | clarifies | a fast-weight outer product = TPR | RDM-01 already uses tensor-product binding; its capacity and crosstalk are predictable (XB4) |
| **Latch** | links | cleanup attractors | the latch = cleanup + gate. A held item is an attractor state, not just a frozen vector |
| **H2 availability** | refines | GNW ignition | test whether availability is bimodal (XB6) |
| **Gestalt organization** | links | slot attention | object-centric slots implement "organize before entry" |

## Revisions proposed (deferred to the final consolidation)

1. **HP-D:**
   - cite P1 as an instance of the VSA/TPR capacity law;
   - add cleanup at entry;
   - name ACT-R as prior art.
2. **Concept doc:** the storage–presence split appears across psychology, neuropsychology, comparative biology *and* cognitive architectures.
3. **Benchmarks:** add the systematicity family XB1–XB3.
