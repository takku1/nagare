# Phase B: computational principles from cognitive psychology

These are principles for an AI system (and for Nagare's Held Present design), each tied to the evidence in Phase A. They constrain or test the design; they are not components to bolt on. The standing rule from `../../ROADMAP.md` applies.

| # | Principle | Evidence (Phase A file) | What it does to our claims |
|---|---|---|---|
| CP1 | **Held content exists in two states:** an active one (decodable, drives behaviour) and a latent one (held, not decodable, reactivatable by cue) | activity-silent WM, ping and TMS reactivation, priority states (02 §3) | refines H1: "held" ≠ "active". The latent state is storage with a privileged path back; the present is the active state |
| CP2 | **The present is graded:** one item in the focus, about 4 in direct access, the rest in activated LTM | Oberauer 2002; Cowan 2001 (02 §1–2) | the Held Present Machine should have one *focus* slot (the operand of the current computation) inside about 4 slots, not K equal slots |
| CP3 | **Short-term loss is interference by similar content, not decay** | Keppel & Underwood; Waugh & Norman; Lewandowsky et al. (02 §4; 03 §2) | the same-set distractor case of P1 is the natural case, not a contrived one. Uniform slowness fails exactly where biology also has to cope |
| CP4 | **Protection works by not encoding distractors** (removal, filtering), not by slower decay | SOB-CS removal; retro-cue protection (02 §3–4) | supports P3: the gate, not the time constant, does the protecting |
| CP5 | **Relevance can be applied after encoding** (retro-cue) | Griffin & Nobre; Souza & Oberauer (02 §3) | the RDM-01 failure is a retro-cue failure: the query arrives, then the retrieved item must be promoted into a protected state. That is the primary benchmark (B1) |
| CP6 | **Encoding into the present takes time and is protected while it happens** (attentional blink, lag-1 sparing) | Raymond et al.; Wyble et al. (01 §3) | prediction: if a load takes τ steps and the gate closes during it, a blink of about τ follows, with sparing when the next item arrives inside the open window |
| CP7 | **Selection is biased competition with pertinence weights and a capacity-limited race into about K slots** | TVA; Desimone & Duncan (01 §5) | TVA gives a quantitative soft version of the entry gate: $w_x = \sum_j \eta(x,j)\pi_j$ is ρ, and $\pi$ is relevance |
| CP8 | **Goal relevance dominates salience, but salience still captures** (contingent capture, Folk et al. 1992 [K]) | 01 §1, §5 | supports P2's split: surprise or salience is a secondary signal, relevance the primary one |
| CP9 | **Control is top-down bias on competing pathways; conflict is a monitorable quantity that recruits control** | Cohen et al. 1990; Botvinick et al. 2001 (01 §2) | extends H5: a monitor variable besides occupancy is conflict energy $E = -\sum w_{ij}a_ia_j$, fed to the gate |
| CP10 | **Task sets persist (inertia) and must be actively released** | Allport; Mayr & Keele (01 §4) | release (the γ term of the hold criterion) is an active, costly operation, separate from entry |
| CP11 | **Capacity counts compressed units: slots hold pointers to LTM structure** | chunking; S.F.; long-term WM (02 §6; 03 §4) | a slot can hold a *key into S* rather than a value, which extends effective capacity without more slots |
| CP12 | **Order comes from binding items to a slowly drifting context** | TCM; SIMPLE; lag-CRP (03 §3) | gives slow units a role: slow, uniform drift is the right code for *time and context*, the wrong one for *content* (C1). The failed `leak` arm should become a context signal, not a holder |
| CP13 | **Learning is driven by shared prediction error (blocking)** | Rescorla–Wagner (06 §1) | testable directly on the RDM-01 delta write |
| CP14 | **Commitment = accumulation to a bound; the bound sets the speed–accuracy tradeoff** | DDM, SPRT, LIP ramps (05 §1) | an operational test of the "commitment regime" of the plastic-kernel theory: look for DDM signatures without a built-in threshold |
| CP15 | **Practice turns computation into retrieval** | instance theory (06 §2) | S storage can replace fast-state computation for practised mappings; an observable shift with training |
| CP16 | **Fast and slow learners must be complementary; interleaving avoids catastrophic interference; spacing helps retention** | CLS, spacing (03 §5, §7) | curriculum and write-schedule constraints for S |
| CP17 | **Generalization falls exponentially with distance in a learned metric; difficulty tracks description length** | Shepard; GCM; Feldman (04 §2) | lets us read representational geometry off generalization gradients in z or S |
| CP18 | **Relational reasoning is limited by how many role bindings can be active at once (~4)** | Halford; LISA (04 §3) | the composition limit (P4) has a human counterpart. Breadth B of the present bounds relational complexity |

## Deliberately not translated into components

These phenomena are described in Phase A but give no benchmark, dissociation or constraint here:
- Prospect-theory valuation curves and specific heuristics (relevant to `../affective/` and decision later, not to holding);
- imagery vividness (Galton, aphantasia);
- the Yerkes–Dodson arousal curve;
- choice-induced preference change.
