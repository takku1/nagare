# Computational models of development

All [K] except Baldwin [V].

| Model | Phenomenon | Mechanism | Lesson |
|---|---|---|---|
| **Munakata 1998; Munakata, McClelland, Johnson & Siegler 1997** | A-not-B; looking before reaching; object permanence | a recurrent PDP network. **Latent** Hebbian weight changes from A trials vs an **active** recurrent trace for B; stronger recurrence models age | "knowledge" is graded; tasks differ in how much active strength they require |
| **Thelen, Schöner, Scheier & Smith 2001** | A-not-B, including posture, number of trials and delay | dynamic neural field u(x,t): τu̇ = −u + h + S(x,t) + ∫w(x−x′)σ(u(x′))dx′ + preshape. The preshape is a memory trace of past peaks. Self-sustained peaks need strong local interaction (older) | holding = **a self-sustained attractor peak**; history = a slow memory trace; development = a change of parameters crossing a bifurcation |
| **Spencer, Schöner et al. (DFT for spatial WM)** | the "drift" of spatial memory toward reference axes changes with age | coupled perceptual and WM fields; peaks sharpen with age (the spatial precision hypothesis) | — |
| **Elman 1993** | grammar learning | SRN with incremental memory or input | starting small [DEBATED: Rohde & Plaut 1999] |
| **McClelland 1989** | balance-scale stages | feed-forward network | stage-like transitions from continuous learning |
| **Shultz, Mareschal & Schmidt 1994** | conservation and balance scale | cascade correlation: networks that *grow* units | constructivist growth in structure |
| **Plunkett & Marchman 1991; Rumelhart & McClelland 1986** | U-shaped past tense | pattern associator with vocabulary growth | — |
| **Rogers & McClelland 2004; Saxe et al. 2019** | progressive differentiation of concepts | deep linear networks learn modes in order of singular value: σ_k determines the time of learning | the order of development follows the input statistics |
| **Sirois & Mareschal 2004** | habituation and novelty preference | auto-encoder; looking ∝ reconstruction error | habituation = learning to predict |
| **Oudeyer et al. 2007 (IAC)** | self-organized developmental stages in robots | intrinsic reward = learning progress (a decreasing prediction error) | curriculum without a teacher |
| **Baldwin 1895** [V] | circular reaction | self-repeating sensorimotor loops varied by accommodation (`raw/baldwin`:1430–1433, :7896) | the ancestor of sensorimotor learning loops |

## A-not-B as a formal test case

Write the decision at test as a competition between a latent bias for A and an active hold for B:

- latent bias: L_A = n_A·δ, where δ is the weight change per A trial;
- active hold: H_B(Δ) = H_0·ρ^Δ, which decays over a delay of Δ steps.

The infant errs when L_A > H_B(Δ), that is, when Δ > log(H_0 / (n_A δ)) / log(1/ρ).

The critical delay therefore:
- rises with hold strength H_0 and retention ρ (age);
- falls with the number of A trials n_A.

All three effects are observed (Diamond 1985; Smith et al. 1999).

This is HP-D's comparison in miniature. A leaky hold (ρ < 1) with no protection always loses to latent history at a long enough delay; a latched hold (ρ = 1) never does (P3). Development = **ρ → 1 and gating** (`../ai/mapping.md`).
