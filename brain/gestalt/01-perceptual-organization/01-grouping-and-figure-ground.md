# Perceptual organization: grouping, figure–ground, completion, multistability

All [K] unless marked. Main reviews: Wagemans et al. (2012a, b); Palmer (1999), ch. 6–7.

## 1. Grouping principles

| Principle | Statement | Origin |
|---|---|---|
| Proximity | near elements group | Wertheimer 1923 |
| Similarity | elements alike in colour, shape, size or orientation group | Wertheimer 1923 |
| Common fate | elements moving or changing together group | Wertheimer 1923 |
| Good continuation | elements on a smooth path group; sharp turns break the grouping | Wertheimer 1923 |
| Closure | elements forming a closed region group | Wertheimer 1923; Koffka 1922 [V :1147] |
| Symmetry and parallelism | symmetric or parallel contours bind as one figure | Kanizsa 1979 |
| Common region | elements inside the same bounded region group (it can override proximity) | Palmer 1992 |
| Element connectedness | connected elements group, very strongly | Palmer & Rock 1994 |
| Synchrony | elements that change at the same moment group, even without common motion | Lee & Blake 1999 |
| Uniform connectedness | connected regions of uniform property form the entry-level units | Palmer & Rock 1994 |
| Past experience | familiar configurations group | Wertheimer 1923; Peterson 1994 |

**Combining principles.** When two principles conflict, the stronger wins. Kubovy & van den Berg (2008) found proximity and similarity combine *additively* in log-odds (see `02-formal-models`).

**Where grouping happens.** Grouping happens both before attention and after it. Some grouping is preattentive and affects behaviour without awareness (Moore & Egeth 1997). Some needs attention, and is not reported under inattention (Mack et al. 1992). Grouping can also follow constancy and depth processing (Rock & Brosgole 1964; Palmer 2003), so it is not only an early stage. [DEBATED]

## 2. Figure and ground

**Rubin (1915/1921).** The figure has shape, looks thing-like and lies in front. The ground has no shape at the shared border and continues behind the figure. The **border belongs to the figure** (`raw/rubin-1921-...`:89–97, :2367). The ground is also remembered poorly. [V for the description]

**Figural cues** (each biases which side becomes figure):
- smaller area;
- surroundedness;
- convexity (Kanizsa & Gerbino 1976);
- symmetry;
- lower region (Vecera, Vogel & Woodman 2002);
- extremal edges;
- familiarity of the shape (Peterson & Gibson 1994): recognition can influence figure assignment, which is evidence against strictly feedforward figure–ground.

**Border ownership** (Zhou, Friedman & von der Heydt 2000). About half of orientation-selective cells in V2 (and some in V1) code which side of an edge owns it. They are selective within about 10–25 ms of response onset, and they depend on context far outside the receptive field. Proposed mechanisms are recurrent "grouping cells" or feedback (Craft et al. 2007). [K]

## 3. Completion

- **Amodal completion** (Michotte, Thinès & Crabbé 1964). Occluded parts are perceived as present but not seen. The visual system resolves completion within about 100–200 ms (Sekuler & Palmer 1992).
- **Modal (illusory) contours** (Kanizsa 1955/1979). Inducers create a seen contour and a brighter surface. V2 cells respond to illusory contours (von der Heydt, Peterhans & Baumgartner 1984).
- **Relatability** (Kellman & Shipley 1991). Two edges complete if their extensions meet smoothly, at a bend of at most 90°.
- **Transparency** (Metelli 1974). Scission of luminance into layers, with algebraic constraints on reflectance and transmittance.

## 4. Organization in time

- **Apparent motion** (Wertheimer 1912 [V]; Korte 1915). **Korte's third law:** for optimal apparent motion, a larger spatial separation needs a longer interval. This holds at low speeds and reverses at high ones (Gepshtein & Kubovy 2007).
- **Motion correspondence:** which element is matched to which across frames. Solved by minimal-distance and smoothness priors (Ullman 1979); the motion quartet is bistable.
- **Auditory scene analysis** (Bregman 1990). Streaming by frequency proximity and rate (van Noorden 1975): the same Gestalt principles apply in time and frequency.

## 5. Multistability

- **Ambiguous figures:** the Necker cube, Rubin's vase–faces, the duck–rabbit. Perception alternates between interpretations; the input is constant.
- **Binocular rivalry.** Different images to the two eyes alternate in dominance. **Levelt's propositions (1965)** concern the stimulus strength of each eye. Brascamp et al. (2015) revised them: raising the strength of one eye mostly shortens the *other* eye's dominance.
- **Dominance durations** are roughly gamma or lognormal distributed and serially independent, with a coefficient of variation around 0.4–0.6.
- **Mechanism.** Mutual inhibition between competing populations, plus slow adaptation, plus noise. The balance between adaptation-driven oscillation and noise-driven switching between attractors is set by the data (Moreno-Bote, Rinzel & Rubin 2007; Shpiro et al. 2009).
- **Voluntary control is limited.** Attention can lengthen dominance of one interpretation but cannot stop alternation (Meng & Tong 2004).

## 6. Global and local

- **Global precedence** (Navon 1977). In hierarchical letters (a large H made of small S's), the global form is processed faster and interferes with the local one, but not vice versa. This depends on size and sparsity (Kimchi 1992). [K]
- **Configural superiority** (Pomerantz, Sager & Stoever 1977). Adding the same context to each element can make discrimination *easier*, because emergent features (closure, orientation of a configuration) are detected faster than the parts. [K]
- Cattell's whole-word result (1886) is an early instance; see `../cognitive-psychology/maps`.

## Summary of principles

1. Elements are grouped by several cues (proximity, similarity, common fate, continuation, closure, region, connectedness, synchrony), which combine roughly additively in log-odds.
2. Figure–ground assignment is a global, context-dependent decision that is made fast and gives the border to one side.
3. The system fills in structure that the input lacks (amodal completion, illusory contours) using smoothness and relatability priors.
4. Organization runs in time as well as space (apparent motion, streaming).
5. With ambiguous input, organization alternates between stable states, driven by competition, adaptation and noise.
6. Wholes and emergent features can be processed before, and faster than, their parts.
