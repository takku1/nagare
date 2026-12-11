### 1. Core Thesis

**Nagare** is a self-writing computational medium in which activity updates slower state, and slower state reshapes how future activity evolves—producing memory, context, logic, and decisions without hardcoded modules. Comparing games and complex systems gives a controlled way to test which organizational principles recur across rule systems and how they map onto Nagare.

---

### 2. What Nagare Actually Needs From Games & Complex Systems

Strip away the game tour and metaphors; keep only what helps Nagare's design and experiments:

* **Relational & structural logic (Hex / virtual connections):** Effective logical roles (AND-, OR-, XOR-, NOT-like behavior) can arise from structural connectivity and mutual exclusion/enabling rather than dedicated gate nodes.
* **Urgency vs. value vs. activity (Go thermography):** Distinguish four things that are easy to conflate:
* **Activity:** how much update/computation is happening.
* **Uncertainty:** how unresolved a representation is.
* **Value:** how consequential a state/configuration is.
* **Urgency:** how much benefit comes from spending compute *right now* rather than later (fixes the "surprise = relevance" conflation).


* **Constraint propagation & latent state (Sudoku / Poker):** Local constraints narrow feasible states across the medium, and inference must handle partial/hidden state.
* **Multi-scale coarse-graining (Renormalization / statistical mechanics / dynamical systems):** Track how higher-order patterns and attractors emerge from local interactions—and compare against baselines rather than assuming extra machinery is needed.

---

### 3. Minimal Formalism Needed for Nagare

* **System state & co-evolution:**

$$\mathcal{G} = (V, E, X, \mathcal{T}, \mathcal{C}, J)$$



with coupled state and relational updates:

$$X_{t+1} = \Phi(X_t, E_t, u_t), \qquad E_{t+1} = \Psi(E_t, X_t, X_{t+1})$$



(where $E$ is the slower/relational state and $X$ is fast activity, subject to constraints $\mathcal{C}$).
* **Observer diagnostics (not built-in modules):** Macroscopic or multi-scale observables $q_t^{(k)} = \Gamma_k(\dots)$ are used strictly to *measure* whether higher-order structure, basins, or routing emerge—never added as hardcoded cognitive boxes.

---

### 4. Candidate Principles (To Test, Not Implement as Modules)

1. **Relational identity:** A unit's role depends on its interactions and coupling.
2. **Contextual regime shifts:** Background/slow state alters effective behavior for the same input.
3. **Constraint propagation:** Local updates restrict or enable states elsewhere.
4. **Competing / cooperative configurations:** Configurations reinforce, inhibit, or resolve into attractors.
5. **Potentiality:** Configurations bias future transitions before completion.
6. **Reflexive adaptation:** Activity modifies the slower state that governs subsequent activity.

---

### 5. Immediate Actionable Need

Pick **one** concrete testbed (e.g., a small Hex-like or constraint/routing task) and run it against the Nagare loop with **strict baselines and ablations** (no-write, fixed-gate, and standard non-emergent baselines) rather than expanding the taxonomy further.