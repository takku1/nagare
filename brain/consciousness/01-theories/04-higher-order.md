# Higher-Order Theories (HOT)

**Proponents**: David Rosenthal (HOT), David Armstrong and William Lycan (HOP / inner sense), Peter Carruthers (dispositional HOT), Richard Brown (HOROR), Hakwan Lau (Perceptual Reality Monitoring), Axel Cleeremans (radical plasticity), Joseph LeDoux (higher-order theory of emotion).
**One line**: a mental state is conscious when it is the target of a suitable higher-order representation, i.e., when the subject represents itself as being in that state.

## 1. Core distinction

- **First-order state** (FOS): represents the world (e.g., a V4 representation of red).
- **Higher-order state** (HOS): represents a first-order state (e.g., "I am seeing red").

Transitivity principle (Rosenthal): a conscious state is one *we are aware of being in*. Unconscious perception = FOS without an appropriate HOS.

## 2. Variants

| Variant | HOS is… | Notes |
|---|---|---|
| HOT (Rosenthal) | an occurrent, assertoric, non-inferential thought | phenomenal character determined by how the HOT represents the FOS |
| HOP / inner sense (Armstrong, Lycan) | a quasi-perceptual monitoring | analogous to a sense organ pointed inward |
| Dispositional HOT (Carruthers) | FOS *available* to a HOT system | reduces cognitive load objection |
| Self-representational (Kriegel) | the state represents itself | same-order theory |
| HOROR (Brown) | the HOR *is* the conscious state | no need for the target to exist |
| PRM (Lau) | a discriminator tagging FOS as reliable reflection of the present world vs noise/memory/imagination | computational, ties to metacognition |
| Radical plasticity (Cleeremans) | learned meta-representations: the brain learns a theory of its own states | consciousness is learned |

## 3. Signal detection math

Most empirical HOT work is built on signal detection theory (SDT).

**Type-1** (stimulus discrimination). With hit rate $H$ and false alarm rate $F$:

$$d' = z(H) - z(F), \qquad c = -\tfrac{1}{2}\big[z(H) + z(F)\big]$$

$z(\cdot) = \Phi^{-1}(\cdot)$, inverse standard normal CDF.

**Type-2** (metacognition): how well confidence discriminates one's own correct from incorrect type-1 responses.
- Type-2 ROC: $P(\text{high conf} \mid \text{correct})$ vs $P(\text{high conf} \mid \text{incorrect})$ across criteria.
- **meta-d'** (Maniscalco & Lau 2012): the type-1 $d'$ an ideal SDT observer would need to produce the observed type-2 ROC.
- **M-ratio** $= \text{meta-}d' / d'$. Metacognitive efficiency independent of task performance. $M = 1$: ideal; $M < 1$: information lost between levels.

Why this matters: HOT predicts that awareness can vary while $d'$ is held fixed. That dissociation is the core experimental lever.

## 4. Perceptual Reality Monitoring (Lau 2019, 2022)

- First-order sensory cortex is active for perception, imagery, memory and noise.
- A higher-order mechanism (prefrontal) estimates whether current first-order activity is a reliable reflection of the external world now.
- Computational analogue: the **discriminator** in a GAN deciding real vs generated.
- Conscious perception = first-order activity tagged "real, now."
- Predicts: hallucinations as discriminator failure; blindsight as first-order signal that fails the tag; inflation of subjective awareness in the periphery (Odegaard, Lau et al.).

Simple model: first-order representation $x \sim \mathcal{N}(\mu_s, \sigma^2)$. HOS computes $\Lambda(x) = \log \frac{p(x \mid \text{signal})}{p(x \mid \text{noise})}$; reports "aware" iff $\Lambda(x) > \kappa$. Awareness criterion $\kappa$ can shift independent of $d'$.

## 5. Evidence

| Finding | Status |
|---|---|
| **Blindsight**: above-chance discrimination in scotoma with denial of seeing (Weiskrantz) | [established] phenomenon; FOS without awareness |
| Matched $d'$, different awareness, difference in DLPFC (Lau & Passingham 2006, metacontrast masking) | [supported] |
| TMS to DLPFC lowers meta-$d'$ and visibility without changing $d'$ (Rounis et al. 2010) | [supported], replication mixed |
| Anterior PFC gray matter volume predicts metacognitive ability (Fleming et al. 2010) | [supported] |
| PFC lesions affect metacognition but rarely abolish experience | [contested] interpretation |
| No-report designs reduce PFC activity | challenges HOT (and GNWT) |

## 6. Critiques

1. **Targetless / misrepresenting HOTs**: if a HOT represents a nonexistent FOS, is there experience? HOT says yes (Rosenthal, Brown), which detaches experience from first-order content.
2. **Over-intellectualization**: animals and infants may lack sophisticated HOTs but appear conscious. Responses: HOS can be simple, non-conceptual.
3. **Rock objection**: representing a rock doesn't make it conscious. Answer: only *mental* states can be conscious; HOT is about state consciousness.
4. **Metacognition ≠ consciousness**: confidence can be dissociated from awareness; metacognition about unconscious processes exists.
5. **PFC lesion data**.

## 7. Connections

- **GNWT**: overlapping anatomy (PFC). GNWT needs broadcast only; HOT needs representation *of* the state.
- **PP**: higher-order = precision/confidence estimation over first-order inference.
- **AI**: indicator properties HOT-1..4 (Butlin et al. 2023), including metacognitive monitoring that distinguishes reliable perceptual representations from noise. See `05-synthesis/02`.
