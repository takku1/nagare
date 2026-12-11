# Phase B: the formal time-structure of the held present

The roadmap item: **retention and protention as the formal time-structure of the held present**, extending M2 and James's specious present.

| # | Principle | Source | Consequence for the design |
|---|---|---|---|
| PH1 | **The present is a window with internal temporal structure** | Augustine, James, Husserl [V] | HP-D's slots hold items without temporal order. Add a *retention buffer*: an ordered, fading trace of the last w steps, distinct from the slots |
| PH2 | **Retention ≠ recollection** | Husserl [V] | retention is held in the present (no retrieval); recollection is reproduction from S. In the HPM, retention lives in the free state f or a short buffer; recollection is an S read. NB1-style lesions should spare retention and abolish recollection |
| PH3 | **Retentions are nested (retentions of retentions)** | Husserl [V] | a recursive encoding r_t = Φ(impression_t, r_{t−1}) preserves order and recency implicitly. A delay-line / reservoir with a decodable *time-since* code (time cells, Laplace-transform memory: Howard & Shankar) |
| PH4 | **Protention: the immediately anticipated is part of the present** | Husserl [V] | the free state carries a prediction p_t of the next input. The prediction error ε already computed in RDM-01 is the protention's fulfilment or disappointment signal |
| PH5 | **The present is revisable within its window (postdiction)** | Grush; the cutaneous rabbit; flash-lag | allow the retention buffer to be *smoothed* by new input (backward revision) before items are committed to slots. Commitment (latch) should happen at the edge of the window |
| PH6 | **The flow is self-aware (longitudinal intentionality)** | Husserl | the monitor (H5) needs access to the retention structure itself (ordering, "just was"), not only to slot occupancy. This extends the currency tag (NP9) to a time-since tag |
| PH7 | **Width of a few seconds; multiple timescales** | James; Varela; Pöppel | parameterize the window w; expect different behaviour at the elementary (steps), integration (window) and narrative (slot / S) scales |

## The structure, formalized

At step t the **held present** is

$$\mathcal{P}_t = \big(\underbrace{\iota_t}_{\text{impression}},\; \underbrace{R_t = (\rho_t^{(1)}, \dots, \rho_t^{(w)})}_{\text{retention}},\; \underbrace{\pi_t}_{\text{protention}},\; \underbrace{H_t}_{\text{slots}}\big)$$

- **Impression:** ι_t = encoding of x_t.
- **Retention:** R_t = shift(R_{t−1}, ι_t), with fading weights λ^j. Optionally revised: ρ^{(j)}_t ← smooth(ρ^{(j)}_{t−1}, ι_t) for j ≤ l (the postdictive window).
- **Protention:** π_t = predict(R_t, H_t, S_t).
- **Fulfilment signal:** ε_{t+1} = ι_{t+1} − π_t.
- **Slot entry:** an item at retention depth l (the window edge) may be latched into H by ρ (relevance). That is, commitment happens after the revision window closes.

This unifies:
- James's specious present (the width w);
- Husserl's structure (ι, R, π);
- Grush's smoothing and prediction;
- HP-D's slots (H) as the long-hold layer beyond the window.
