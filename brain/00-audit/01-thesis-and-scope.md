# Audit thesis and scope

## The question

Do not ask "is rev15 like a brain?" Ask: **which biological mechanisms perform computational work that rev15 lacks, and what is the simplest mathematical equivalent of each that we can build, ablate and falsify?** Biological detail is admitted only when it buys a computational function we can test.

## Why a biological audit and not another architecture comparison

Rev15 §9 already compares the fabric against conventional and mechanism-isolating controls. Those comparisons ask whether an ingredient we *have* is needed. They cannot reveal ingredients we *lack*. Nervous systems are the one existence proof of the capabilities the program targets (continual learning, damage recovery, self-regulation, organization developing from local laws), so they are the natural place to look for missing ingredients.

## The brain is several computational systems in one medium

There is no single accepted mathematical model of the brain. There are families of models at different scales (ion channels, compartments, cells, populations, whole-brain fields), and the hard open problem is linking them (Ramaswamy 2024; D'Angelo & Jirsa 2022) [LIT]. Organization runs both ways: microscopic activity produces macroscopic dynamics, and macroscopic state (arousal, neuromodulator tone, rhythms) feeds back on microscopic processing (Shine et al. 2021) [LIT].

Rev15 lives almost entirely at the unit and local-network scale. It has analogues of some synaptic and population mechanisms and almost none of the regulation that connects scales.

## The missing dimension: activity that changes the medium

Rev15's activity changes *what* the fabric holds. In a nervous system, activity also changes *how* the medium processes what it holds:

| Layer | What happens | Rev15 today |
|---|---|---|
| activity | information exists as state | $z_t$, registers $\rho,q$ |
| interaction | information acts on information | coupling $C$, bind/unbind |
| modulation | activity changes how computation occurs (gain, excitability, learning rate) | gates $a_t,c_t$ only; no general modulation |
| plasticity | experience changes future computation within the agent's lifetime | gradient descent only (offline); §7.2 staged |
| organization | useful structure develops | §6–§7.2 staged (Stage 2) |
| self-regulation | the system keeps itself in a working regime | clipping, monitoring and guards imposed from outside (§5.6) |
| higher-order cognition | the system represents and regulates its own computation | H9–H10, out of scope until Stage 6 |

The audit's central claim [PROPOSAL]: the starting conception of the fabric (computational atoms whose interactions yield organization) is incomplete without the modulation, plasticity and self-regulation layers. That claim is a design hypothesis, testable mechanism by mechanism.

## The five coupled spaces

The note proposed extending the state into coupled spaces with different update rates, not separate cognitive modules:

| Space | Content | Rev15 status |
|---|---|---|
| activity | $z_t$ and registers | CORE |
| synaptic state | short-term facilitation/depression, eligibility | absent |
| modulatory | a few global or regional signals and per-unit receptor sensitivities | absent |
| homeostatic | running activity estimates and set-point controllers | absent (external guards only) |
| organization | mask $A$, gates $g_t$ | STAGED (Stage 2) |

`04-architecture/organism-state.md` (planned) writes this in rev15 notation and resolves the symbol clashes with the spec (rev15 already uses $\mathcal F_t$, $M_t$ and $S$ for other things).

## Scope and non-claims

- No mechanism here is claimed to make rev15 more intelligent. Each is a hypothesis with a matched control.
- "Biologically inspired" is never evidence. A mechanism earns its place by beating its matched control on a task where it should matter, under rev15 §12 statistics.
- Fitting biological data (ZAPBench, MICrONS) is a **separate validation track**. Predicting neural activity does not imply capability, and capability does not imply biological fidelity.
- No consciousness, understanding or emergence claims (rev15 §1 non-claims stand).
- The kitchen-sink risk is real. Adding ten mechanisms at once would make attribution impossible. The roadmap adds one mechanism per experiment, each with an off switch that restores rev15 exactly (identity at init, like the operator-action variant ψ = 0).

## Design principle carried from rev15

Every new mechanism must start as the identity: at initialization, the extended fabric computes exactly what rev15 computes. This preserves the rev15 reference, makes every extension an ablation of itself, and follows the pattern rev15 already uses (ψ = 0 at init, §5.4).
