# Phase B: computational principles from development

Development contributes **order and conditions**: which capacities appear when, what makes them appear, and how the transitions look.

| # | Principle | Evidence | Consequence for the design |
|---|---|---|---|
| DP1 | **Holding against latent history is a late, delay-dependent capacity** | A-not-B: the tolerated delay rises about 2 s/month; PFC-dependent | the A-not-B task is the cleanest behavioural test of P2 vs P3: latent weights (S) favour A, and only a protected hold of B beats them at long delay |
| DP2 | **Active vs latent representations compete; development strengthens the active side** | Munakata's model; DCCS; DFT self-sustained peaks | the HPM's slots are the active side and S is the latent side. Growth = ρ → 1 plus gating (P3), or a bifurcation into self-sustained peaks |
| DP3 | **Knowing comes before doing: decodable rules can lose to practised responses** | DCCS 3-year-olds state the rule; looking succeeds before reaching | the same as NP6: H2 needs causal tests. Measures with different demands (decode vs act) give different "ages of competence" |
| DP4 | **Development can be a bifurcation, not a gradual slide** | DFT: peaks become self-sustaining past a critical interaction strength; stage-like transitions | expect abrupt onset of holding as a parameter (gate gain, recurrence) crosses a threshold. Track training curves for discontinuities |
| DP5 | **Stage-like behaviour can come from continuous learning** | balance-scale and past-tense networks; mode-by-mode learning in deep linear nets | don't read Nagare's training plateaus and jumps as module installation. Check the spectrum of the task statistics first |
| DP6 | **Order of acquisition follows input statistics: broad before fine** | Rogers & McClelland; Saxe et al. | a predictable order of task competences in Nagare from the singular values of the input–output map |
| DP7 | **Object-based capacity of about 3 is present early** | infant object files; the cracker task | K ≈ 3–4 slots need not be learned; they can be architectural. What develops is control of the slots |
| DP8 | **Focus capacity and relevance filtering keep growing** | Cowan: 1–2 → 3–4; retro-cue benefits at about 7–10 | ρ (relevance) develops after holding; a curriculum should introduce selection demands after holding demands |
| DP9 | **Attention and learning follow learning progress, an inverted U over predictability** | Goldilocks; Oudeyer IAC; surprise boosts learning | a surprise gate should be *non-monotonic* or progress-based. Pure surprise-driven writing (the latch arm) is the wrong objective (consistent with P2) |
| DP10 | **Habituation = learning to predict; dishabituation = prediction error** | Sokolov; HAB auto-encoder | the S write already implements habituation (delta rule). Novelty → write is right for *storage*; it is not a hold signal |
| DP11 | **Capacities are use-dependent and fade without practice** | Preyer's concealed-object training [V]; critical periods | curriculum: keep exercising earlier skills (replay or interleaving) or they decay |
| DP12 | **Scaffolding: assistance that fades** | Wood, Bruner & Ross; ZPD | train with oracle-cued holding (external ρ), then fade the oracle so the network must generate ρ itself |
| DP13 | **Starting small helps sometimes, not always** | Elman vs Rohde & Plaut | treat a growing memory window as an *ablation* in the curriculum, not an article of faith |
| DP14 | **Composition develops after holding** | juxtaposition and syncretism before integration; formal operations late | the curriculum order is hold → select → compose → regulate |

## Not translated into components

These have no direct Nagare analogue at this stage:
- theory of mind;
- animism and artificialism;
- essentialism;
- conservation contents.

They are kept as possible later probes. Social scaffolding is used only as a training regime (DP12).
