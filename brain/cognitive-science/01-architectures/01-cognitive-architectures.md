# Cognitive architectures

All [K].

## 1. ACT-R (Anderson 2007; Anderson et al. 2004)

**Modules and buffers.** Each module (declarative, goal, imaginal, visual, manual) talks to a central production system only through a **buffer that holds one chunk**.
- The **goal buffer** holds current control state.
- The **imaginal buffer** holds the problem representation.
- This is a slot architecture with K ≈ 1 per buffer. Total "WM" is the buffer contents, about 4 across buffers, plus the activation of declarative memory.

**Declarative memory** (the base-level learning equation):

$$A_i = \ln\Big(\sum_{j=1}^n t_j^{-d}\Big) + \sum_k W_k S_{ki} + \varepsilon$$

- the decay is d ≈ 0.5;
- the second term is spreading activation from buffer contents;
- retrieval probability is P = 1/(1 + e^{−(A−τ)/s});
- retrieval time is T = F e^{−A}.

This reproduces power-law forgetting, practice and spacing effects (Pavlik & Anderson 2005).

**Production system:**
- One production fires every about 50 ms.
- Utility learning: U ← U + α(R − U).
- The serial bottleneck explains dual-task costs.

**Neural mapping:**
- buffers ↔ cortical regions;
- production matching ↔ basal ganglia (striatum);
- the goal buffer ↔ DLPFC;
- the imaginal buffer ↔ posterior parietal cortex;
- fMRI predictions are validated (Anderson et al. 2008).

## 2. Soar (Laird 2012)

- Working memory is a graph of working-memory elements, matched by productions.
- **Impasse → substate → chunking** (learning a new rule from the resolution).
- Episodic and semantic memories were added in Soar 9.
- The decision cycle runs about every 50 ms.

## 3. Global Workspace Theory and LIDA

**GWT** (Baars 1988; Dehaene's global neuronal workspace, 1998–2011): specialist processors compete for a limited-capacity workspace whose content is *broadcast* to all of them. The "ignition" is non-linear, all-or-none.

**LIDA** (Franklin et al. 2016) runs a cognitive cycle of about 260–390 ms:
1. perception;
2. local associations;
3. competition for consciousness via attention codelets;
4. broadcast;
5. action selection;
6. learning.

## 4. Other

- **EPIC** (Kieras & Meyer 1997): parallel productions, peripheral constraints.
- **CLARION** (Sun): explicit and implicit levels.
- **Spaun / the Semantic Pointer Architecture** (Eliasmith et al. 2012): 2.5 million spiking neurons, 8 tasks, with **semantic pointers** (compressed VSA vectors) held in WM by recurrent attractors and routed by a basal-ganglia model.
- **Common Model of Cognition** (Laird, Lebiere & Rosenbloom 2017): the consensus core is WM with buffers, procedural memory (≈ 50 ms cycle), declarative memory, perception and motor modules, and learning in every module.

## 5. Comparison with the Held Present Machine

| Feature | ACT-R | Soar | GWT | HPM (HP-D) |
|---|---|---|---|---|
| Held content | 1 chunk per buffer | WM graph | workspace content | K slots |
| Entry | retrieval or production request | production actions | competition and ignition | gate a = e ∨ r with relevance ρ |
| Protection | the buffer holds until changed | persists until removed | sustained ignition | latch (P3) |
| Release | production clears or overwrites | removal | new ignition | release r |
| Monitor | (none explicit; buffer state is matchable) | impasse detection | — | occupancy and currency bits |
| Storage | declarative activation (power law) | semantic and episodic | long-term processors | S (fast weights) |
| Selection | production utility (RL) | preferences | attention codelets | ρ |

**Convergence:** all of them separate a small, protected, explicitly-entered current state from a large store with graded activation. That is exactly storage vs presence. ACT-R's buffers are the closest existing analogue of HPM slots.
