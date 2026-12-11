# Nagare: adaptive memory geometry and endogenous computation

Research proposal, 2026-12-11. Exploratory, not an approved confirmation protocol.

## Starting point
N5k combines input-keyed fast synapses, adaptive write/retention, recurrent activity and symbol recommitment. N1k isolates input keying. Reported development results: S3 length 1024 perfect; N5k held-out two-operation composition 96–100%; hard MQAR (32 pairs, length 256, seed 100) 89.81% query accuracy, 2.34% whole-sequence accuracy. Transformer 99.98% / 99.41%. These are prior reviewed results, not a fresh repository audit. Preserve N5k and its confirmation protocol.

## Central hypothesis
A medium can acquire functional organization by regulating the geometry of its own storage, retrieval and transitions. Separate addresses enough to avoid interference, preserve useful associations, reconstruct content, and let reconstructed content initiate further computation. Do not claim consciousness or scientific priority.

## A. Local interference-aware plasticity (first priority)
For row i with k incoming edges, local address a_i, target v_i and fast weights s_i, maintain an inverse regularized address covariance P_i (initially I/delta). A recursive least squares control is:

    e_i = v_i - s_i^T a_i
    g_i = P_i a_i / (lambda + a_i^T P_i a_i)
    s_i <- s_i + g_i e_i
    P_i <- (P_i - g_i a_i^T P_i) / lambda

Use 0 < lambda <= 1, delta > 0, stable factorization and finite precision safeguards. This is classical RLS, not a novel algorithm. It reduces interference for compatible linear targets but cannot overcome rank or information limits. Dense P costs O(N k^2) state and compute; diagonal approximation is a separate heuristic. Compare NLMS, diagonal, full RLS and equal-budget larger N5k. Use same target and address as the actual N5k write path; do not silently change recurrent prediction semantics.

## B. Address geometry and protected context
Learn sparse addresses a=normalize(f_theta(d,z,h)) with balanced usage and a penalty on overlap of distinct keys in the same episode. Same-key noisy cues should remain close; do not use future information. Compare fixed random sparse codes, learned codes and dense keys. Measure local Gram spectra, interference and partial-cue recall.

For local now-key c_i, project an ordinary write into its orthogonal complement: delta_s_perp = delta_s - c_i(c_i^T delta_s)/(c_i^T c_i), for nonzero c_i. This preserves that row's slot contribution for the additive update only; decay still changes it. Earlier Nagare projection experiments were not successful, so test only as a conditional diagnostic with input keying and account for lost degrees of freedom. Generalize to multiple protected directions only if justified.

## C. Multiscale memory and structural allocation
Use S=sum_b S_b, with distinct retention times and a budgeted learned write allocation. Compare equal-state single trace, fixed timescales and adaptive timescales. Slow consolidation should predict future usefulness, not merely copy all fast weights. Test delayed recall, overwrite, continual learning and replay controls. If saturation remains, allow bounded edge replacement based on local residual and usage, with fixed random rewiring and static larger graph controls. Count metadata, allocation cost and lost associations. A growing graph is growing memory, not fixed-state compression.

## D. Endogenous retrieval and parallel perspectives
Separate write address, read query and value; retain external-only control. q=normalize(Q_d d+Q_z z+Q_h h). Read r=S q. Compare multiple sparse queries with a single query at equal compute; concatenate or mix retrieved responses using learned weights. For no-input microsteps use z'=F(z,S,r,h,0), freeze writes initially, then test gated writes. Task: externally cue start, then follow unseen associative chains without intermediate tokens. Intervene on q and S to show causal mediation. Prevent repeated writes from fabricating memory. Compare ordinary RNN, DeltaNet and explicit memory baselines.

## E. Communication geometry and hierarchy
Learn low-rank communication maps between overlapping populations, with bounded gain and balanced activity. Test fixed/random routing, learned routing, and dense recurrence. Use causal lesions, cross-task transfer and held-out compositions to establish specialization, not clustering alone. Add residual/leaky updates z'=(1-alpha)z+alpha phi(...) and normalization only as separate controls; monitor Jacobian finite-time gain and saturation. Mixed selectivity may allow shared units to support multiple roles without fixed modules.

## F. Regulation, temporal context and adaptive depth
Learn retention/write/retrieval/stop policies from local activity, residual, novelty and downstream utility. Residual is not calibrated uncertainty. Train with task loss plus explicit compute/write costs; cap microsteps K and compare fixed K at equal average compute. No teacher at evaluation; distinguish teacher-free training. For temporal context use decaying traces at several timescales and event-dependent state changes; test order, variable rate and elapsed duration separately. NOW is the full current state; now-key is privileged content, not selfhood. Test self-generated vs external changes only after endogenous retrieval works.

## Experimental order
1. Correct remaining accounting and protocol issues; freeze independent confirmation of N5k.
2. Capacity grid N=64/128/256/512, degree=4/8/16/32 where valid; vary pair count, vocabulary, delay independently. Match state, parameters and compute separately; include explicit KV and tuned DeltaNet controls.
3. Factor adaptive write and retention; log address Gram spectrum and per-write damage to prior associations. Compare A and B separately, then factorial if warranted.
4. Test C only if capacity/retention evidence supports it. Test D on autonomous multi-hop recall; then E/F.
5. Report query and whole-episode accuracy, worst age, overwrite errors, state bytes including metadata, FLOPs, wall time, peak memory, sample efficiency. Development seeds first; preregister independent seeds and endpoints before confirmation. Reject additions that fail equal-budget controls.

## Research anchors
- Karmarkar & Buonomano (2007), state-dependent timing: https://pmc.ncbi.nlm.nih.gov/articles/PMC1857310/
- McClelland et al., complementary learning systems: https://web.stanford.edu/~jlmcc/papers/McCGoddard96.pdf
- Dentate gyrus circuits and pattern separation/completion: https://pmc.ncbi.nlm.nih.gov/articles/PMC7115869/
- Direct CA3/DG evidence: https://pmc.ncbi.nlm.nih.gov/articles/PMC3904133/
- Ramsauer et al., modern Hopfield networks: https://arxiv.org/abs/2008.02217 (capacity claims depend on pattern storage and assumptions; not free compression).
- Schlag et al., fast weight programmers: https://proceedings.mlr.press/v139/schlag21a.html
- Gated DeltaNet: https://arxiv.org/abs/2412.06464
- Semedo et al., communication subspaces: https://pmc.ncbi.nlm.nih.gov/articles/PMC6449210/
- Vyas et al., neural population dynamics: https://pmc.ncbi.nlm.nih.gov/articles/PMC7402639/
- Halassa & Kastner, distributed cognitive control: https://www.nature.com/articles/s41593-017-0020-1
- Benna & Fusi (2016), computational principles of synaptic memory consolidation, DOI: 10.1038/nn.4401 (background reference, not freshly verified).

The proposed combination is a research synthesis. Individual mechanisms have substantial prior art. No implementation or experimental validation was performed for this proposal.
