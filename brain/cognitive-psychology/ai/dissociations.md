# Phase B: dissociations for the OIF lesion protocol

These are the behavioural dissociations in cognitive psychology that map onto separable parts of the Held Present design. Each row gives the human pattern, the Nagare intervention that should mimic it, and the predicted pattern if the design is right [PRED]. Patient-based dissociations are left to `../../neuropsychology/` (planned).

| Dissociation | Human pattern | Nagare intervention | Prediction |
|---|---|---|---|
| **Recency vs primacy** | a filled delay removes recency only; a slow rate boosts primacy only (Glanzer & Cunitz) | (i) lesion the hold (force slot gates open); (ii) freeze the S write | (i) removes recency and the retro-cue benefit, spares primacy; (ii) removes primacy and long-term recall, spares immediate recency |
| **Active vs latent** | uncued items are not decodable but are reactivated by a ping (Wolff et al. 2017) | probe z and S for uncued items; then inject a nonspecific "ping" input | uncued items are decodable from S only; a ping makes them transiently decodable on z if the read path S→z is intact |
| **Capacity vs precision** | set size changes the guess rate and precision separately (Zhang & Luck) | vary K (slots) vs the noise in slot content | K changes the guess rate, noise changes precision; a resource-like medium shows only a precision change |
| **Encoding vs maintenance** | the attentional blink (encoding) dissociates from WM capacity limits (maintenance) | vary the load duration τ vs the number of slots K | the blink length tracks τ, not K; the capacity curve tracks K, not τ |
| **Selection vs control** | load raises interference under low perceptual load and removes it under high (Lavie) | vary input load vs ablate the relevance head | relevance-head ablation removes cue-specific protection at every load |
| **Go vs stop** | the stop process is independent of the go process (race model) | an explicit release cue vs a new-entry cue | release (γ) and entry can be impaired separately by ablating r vs g |
| **Automatic vs controlled** | consistent-mapping practice makes search parallel and hard to suppress | train consistent vs varied mappings; then reverse the mapping | consistent-mapping training moves the work into S and costs more on reversal; varied mapping stays in z |
| **Binding vs feature memory** | binding (swap) errors increase without features being lost (Bays et al. 2009) | remove the occupancy monitor; reduce key orthogonality | swap rate rises while feature precision is unchanged |

Interventions use the OIF set (`docs/archive/2026-12-11-pre-core-nagare/Nagare-Organizational-Indicators-Framework.md` §2): clamp, freeze, lesion and inject.
