# Integrated Information Theory (IIT)

**Proponents**: Giulio Tononi (2004–), Christof Koch, Larissa Albantakis, Melanie Boly, Marcello Massimini.
**Versions**: IIT 1.0 (2004), 2.0 (2008), 3.0 (Oizumi, Albantakis & Tononi 2014), 4.0 (Albantakis et al. 2023).
**One line**: consciousness *is* a physical system's maximally irreducible intrinsic cause-effect structure; its quantity is $\Phi$, its quality is the shape of that structure.

## 1. Method: axioms → postulates

IIT starts from properties claimed to be self-evidently true of every experience (**axioms**), then translates each into a requirement on a physical substrate (**postulates**).

| Axiom (experience) | Postulate (substrate) |
|---|---|
| **Existence** — experience exists | Substrate has cause-effect power: can take and make a difference |
| **Intrinsicality** — it exists for itself | Cause-effect power is evaluated from within the system, upon itself |
| **Information** — it is specific: this one | The system specifies a particular cause-effect state |
| **Integration** — it is unitary | The specified cause-effect state is irreducible to that of parts ($\varphi > 0$ under every partition) |
| **Exclusion** — it is definite: this content, this grain | Only the set of units, grain and timescale with **maximal** $\Phi$ counts (the "complex") |
| **Composition** — it is structured | Subsets of units (mechanisms) specify distinctions; their overlaps specify relations; together the **Φ-structure** |

## 2. Formal setup

System: $n$ binary (or discrete) units with state $s \in \Omega$, governed by a **transition probability matrix** (TPM)

$$\mathcal{T}(s' \mid s) = P(S_{t+1} = s' \mid S_t = s)$$

obtained by **causal intervention**: set the system to each $s$ (do-operator), observe $s'$. Background units outside the candidate system are fixed (causally marginalized / conditioned on current state).

Key point: Φ depends on the causal TPM, not on observed statistics or I/O behavior.

## 3. IIT 3.0 quantities

For a mechanism $M$ in state $m_t$ and a purview $Z$:

**Cause repertoire**: $p_{\text{cause}}(z_{t-1} \mid m_t)$, via Bayes with a uniform (max-entropy) prior over past states.
**Effect repertoire**: $p_{\text{effect}}(z_{t+1} \mid m_t)$, with inputs from outside the mechanism perturbed uniformly.

**Integrated information of a mechanism** (cause side):

$$\varphi_{\text{cause}}(m_t, Z) = \min_{\text{partitions } P} D\big(p_{\text{cause}}(Z_{t-1}\mid m_t) \,\big\|\, p^{P}_{\text{cause}}(Z_{t-1}\mid m_t)\big)$$

with $D$ = Earth Mover's Distance (EMD) in 3.0. Same for effect; $\varphi = \min(\varphi_{\text{cause}}, \varphi_{\text{effect}})$ at the purview maximizing each.

A mechanism with $\varphi > 0$ specifies a **concept**. The set of all concepts = **conceptual structure** (a constellation in "qualia space", whose axes are all possible past/future states).

**System-level** $\Phi$: distance (extended EMD) between the conceptual structure of the whole and that of the system cut unidirectionally along its minimum information partition (MIP):

$$\Phi(s_t) = D\big(C(s_t) \,\|\, C^{\text{MIP}}(s_t)\big)$$

**Complex**: the subset of units with $\Phi^{\max}$ that does not overlap a higher-$\Phi$ subset.

## 4. IIT 4.0 changes

- Distance replaced by **intrinsic information**, built on an **intrinsic difference** measure unique under stated properties (Barbosa et al. 2020):

$$ii(s, \bar{s}) = \underbrace{\pi(\bar s \mid s)}_{\text{selectivity}} \cdot \underbrace{\log_2 \frac{\pi(\bar s \mid s)}{\pi(\bar s)}}_{\text{informativeness}}$$

evaluated at the specific state $\bar s$ that maximizes it (the system specifies one cause state and one effect state, not a distribution).
- **System integrated information** $\varphi_s$: the minimum over directional partitions of the loss of intrinsic information, normalized by partition size.
- Explicit **relations** between distinctions (overlapping purviews) are part of the Φ-structure; $\Phi$ (big) = sum of $\varphi$ of distinctions and relations.
- Quality of experience = the unfolded Φ-structure. Space, time-flow have been proposed as specific structural motifs (Haun & Tononi 2019 on spatial extendedness from grid-like lattices).

## 5. Toy intuition

| System | Φ |
|---|---|
| Two units, each copying itself only | 0 (reducible: cut costs nothing) |
| Two units copying each other (XOR-ish feedback) | > 0 |
| Feedforward chain | 0 (no unit is both cause and effect within the system) |
| Large grid of locally coupled XOR / majority gates | can be high |
| Photodiode | minimal |
| Digital computer simulating a brain | ~0 at the hardware level (Tononi & Koch 2015) |

Feedforward ⇒ $\Phi = 0$ is a theorem in IIT: integration requires reentry.

## 6. Computational cost

Number of bipartitions of $n$ elements ~ $2^{n-1}$; all partitions ~ Bell number $B_n$; mechanisms ~ $2^n$, each with $2^n$ purviews. Exact Φ is intractable beyond ~10–12 binary units. Software: **PyPhi** (Mayner et al. 2018).

Empirical proxies (none equal IIT Φ): Φ*, Φ_G, Φ_AR, PCI, neural complexity → see `02-measures/02`.

## 7. Neural predictions

| Prediction | Status |
|---|---|
| Physical substrate of experience is a **posterior cortical hot zone** (parietal, occipital, temporal), grid-like lattices | [supported] — dreaming reports (Siclari et al. 2017), lesion and stimulation data |
| PFC not essential for content of experience | [contested] |
| Cerebellum (feedforward-ish, modular) contributes ~nothing despite having ~80% of neurons | [supported] — cerebellar agenesis cases retain consciousness |
| Content maintained as long as experienced (duration tracking) | [supported] in COGITATE |
| Sustained inter-areal synchronization within posterior cortex during experience | [failed] in COGITATE |
| Inactive but *connected* neurons contribute to experience (unlike active-but-disconnected) | [untested] — distinctive IIT prediction |
| Loss of consciousness with breakdown of integration (NREM, anesthesia) | [supported] via PCI |

## 8. Critiques

1. **Axioms not self-evident**: Bayne (2018); intrinsicality and exclusion are contestable.
2. **Panpsychist consequences**: simple lattices of XOR gates can have higher Φ than humans (Aaronson 2014 "expander graph" objection). Tononi accepted the consequence.
3. **Intractability / unfalsifiability**: Φ can't be measured in brains; proxies don't inherit validity.
4. **Unfolding argument** (Doerig et al. 2019): feedforward equivalents with identical I/O have Φ = 0.
5. **Non-uniqueness**: Φ depends on grain, partition scheme, distance measure; different versions give different rankings.
6. **2023 open letter** (Fleming et al., 124 signatories) labeling IIT "pseudoscience", contested by many. Sociological, not empirical.
7. **Inactive-units prediction** hard to test.

## 9. Connections

- **Information geometry**: Φ_G (Oizumi, Tsuchiya & Amari 2016) defines integration as KL divergence from the full model to its m-projection onto the manifold of disconnected models.
- **Causal emergence** (Hoel): effective information can peak at macro scales, paralleling IIT's exclusion over grains.
- **Synergetics / complexity**: Φ rewards systems that are simultaneously differentiated (many states) and integrated (unified), the same balance as Tononi-Sporns-Edelman neural complexity.
