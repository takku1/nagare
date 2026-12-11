# Review of the starting note

What in `brain/general, starting point - to be deleted.md` holds up, what was corrected, and what was lost in the paste. After this review nothing in that note is needed.

## Verified as stated

| Claim | Check |
|---|---|
| FlyWire: 139,255 neurons, 54.5 million synapses | [V] Dorkenwald et al. 2024, *Nature* 634:124–138 (published figure; the 2023 preprint said 127,978) |
| MICrONS: ~75,000 recorded neurons | [V] MICrONS Consortium 2025, *Nature* 640:435–447: calcium imaging of ~75,909 excitatory neurons in L2–5 across four visual areas, same volume reconstructed by EM |
| ZAPBench: ~70,000 neurons, whole-brain larval zebrafish | [V] ICLR 2025; >70,000 neurons, light-sheet; task is forecasting future activity (Google's framing: the next 30 s) |
| Shine et al. 2021 neuromodulation review | [V] *Nat. Neurosci.* 24:765–776 |
| D'Angelo & Jirsa 2022 multiscale modeling | [V] *Trends Neurosci.* 45:777–790 |
| "Keeping Your Brain in Balance" homeostasis review | [V] exists, *Annu. Rev. Neurosci.* 2024 (vol. 47); **authors not confirmed**, so we cite it by title only |
| Beta blockers act on β-adrenergic receptors, not beta-band rhythms | correct |
| Stuart–Landau is directly incorporated | correct: rev15 step 4 with rotation is the Stuart–Landau (Hopf normal form) oscillator per unit, $\dot z=(\mu+\mathrm i\omega-\beta\lvert z\rvert^2)z$, plus coupling and drive |
| Removing natural rotation barely affected performance | correct for core tasks (E23, A-OMEGA); §5.7 is still pending, so ω's dynamical role is undecided, not refuted |

## Identified

- The "2024 review of data-driven computational neuroscience" is **Ramaswamy 2024**, "Data-driven multiscale computational models of cortical and subcortical regions", *Curr. Opin. Neurobiol.* 85:102842 [V].

## Corrected

1. **FitzHugh–Nagumo "partial dynamical analogy" → absent.** FHN's defining feature is a slow recovery variable producing excitability (a threshold, a spike, a refractory period). Rev15 units have no recovery variable; they sit near a Hopf point. The closest rev15 model is Stuart–Landau, already listed.
2. **Wilson–Cowan "partial" → absent.** Wilson–Cowan is about interacting excitatory and inhibitory populations. Rev15 has no E/I split; it shares only a saturating nonlinearity. See M02.
3. **The three-factor Hebbian term loses phase.** The note proposed $H(z_i,z_j)=\mathrm{Re}(z_i\bar z_j)$. For a *complex* coupling $C_{ij}$, the natural correlational term is the complex product $z_i\bar z_j$, which also learns the phase offset between units (this is the rule of complex-valued/phasor Hopfield networks, Noest 1988). $\mathrm{Re}$ alone keeps only the in-phase part. Rev15 §7.2 uses $\mathrm{Re}$ for an edge-*growth* trace, where a scalar is right; for *weight* learning use the complex form. See M05.
4. **"Harmonic" conflicts with rev15 vocabulary.** Rev15 §7.3 reserves "harmonic" for demonstrated integer frequency ratios. Connectome harmonics (Atasoy et al. 2016) are Laplacian eigenmodes of a structural graph. In this folder they are called **structural modes**.
5. **Notation clash.** The note's $\mathcal F_t=(Z,S,M,H,G,\Theta)$ reuses rev15 symbols with other meanings: rev15 $\mathcal F_t$ is already the full state, $M_t$ is the consolidation registry and $S$ is the slow-step period. `04-architecture/organism-state.md` (planned) uses $s_t$ (synaptic), $e_t$ (eligibility), $m_t$ (modulators), $h_t$ (homeostatic) instead.
6. **Delays are partly present already.** For a narrowband unit with frequency ω, a transmission delay $d$ is a phase shift $e^{-\mathrm i\omega d}$. Complex coupling $C_{ij}=\lvert C_{ij}\rvert e^{\mathrm i\theta_{ij}}$ therefore already represents a delay per edge at each unit's frequency. True delay lines matter only for broadband signals. See M03.
7. **Glutamate and GABA are not modulators.** They are the fast transmitters; in rev15 terms they correspond to the coupling itself. In a complex-valued fabric, "excitatory vs inhibitory" is not a sign but a phase relation (in-phase vs anti-phase coupling) or a separate inhibitory pool. See `01-neuroscience/04-neurotransmitters-and-receptors.md`.
8. **Biological-function benchmark targets were bare numbers.** "≥ 95% of baseline" and "100,000 steps" were stated without seeds, controls or CIs. `05-validation/biological-function-benchmarks.md` (planned) restates each in rev15 §12 form, labelled [PLACEHOLDER].
9. **Papers linked through tracking URLs.** All links in the note carried `utm_source=chatgpt.com` and image/favicon residue. `sources.md` gives clean citations.

## Lost in the paste

- The 0–4 scores in the audit section (rebuilt in `02-scorecard.md`).
- Three interactive figures (receptor block, homeostatic regulation, band plots). They were illustrations, not data; the math they illustrated is in M02 and M04.
- Scale figures in the timescale plot (rebuilt in `04-reference/timescales.md`).

## Not yet verified

- MICrONS synapse count: the note says 500 million; press coverage reports roughly half a billion [!]. Verify against the paper before citing a number.
- The exact final cell count in the Allen GLIF paper (Teeter et al. 2018) [!].
