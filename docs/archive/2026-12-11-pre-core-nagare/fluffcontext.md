### 1. Core Need

**Do not add explicit probability modules, distributions, or geometric objectives to the implementation.** Treat probabilistic behavior and effective geometry as **emergent properties to measure**, not primitives to build.

---

### 2. What to Keep

* **Core distinction:** Nagare is not a probability engine (it does not compute conditional probabilities directly). Even deterministic state updates $X_{t+1} = \mathcal{F}_\theta(X_t, u_t)$ induce a distribution over trajectories when initial state, inputs, or noise are uncertain:



$$p_{t+1}(x') = \int K_{G_t}(x' \mid x, u_t)\, p_t(x)\, dx$$


* **The Nagare difference (plastic transition kernel):** Because activity updates the slower relational state ($G_{t+1} = \Psi(G_t, x_t, x_{t+1}, m_t)$), the transition kernel $K_{G_t}$ itself changes over time—reshaping which future trajectories are accessible or likely.


* **Three operating regimes required from one medium:**
1. **Deterministic / exact** when constraints or relationships are determinate (e.g., logic, exact rules).


2. **Probabilistic / multi-hypothesis** when evidence is incomplete (competing configurations coexist until evidence resolves them).


3. **Decision / commitment** when competing trajectories must collapse into a selected action (requiring consequences/objectives, not just probability estimates).




* **Key caveat to enforce in tests:** Relative activation or attractor proximity is **not** automatically a calibrated probability, and computation does not have to settle to a static fixed point (oscillations, limit cycles, and metastable trajectories are valid outcomes).



---

### 3. Immediate Experimental Action

Test whether **calibrated uncertainty** and **evidence accumulation** emerge naturally from the existing self-writing loop under noisy/incomplete inputs—comparing directly against matched baselines—before adding any probabilistic machinery.