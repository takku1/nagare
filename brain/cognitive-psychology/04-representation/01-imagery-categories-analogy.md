# Mental representation: imagery, categories, analogy

## 1. Imagery and transformation

- **Mental rotation** (Shepard & Metzler 1971). To judge whether two 3-D block figures are the same or mirror images, RT rises **linearly** with the angular difference, at about 60°/s, both in the picture plane and in depth. Cooper & Shepard (1973) found the same with rotated letters. Transformations are analogue: they pass through intermediate states. [K]
- **Image scanning** (Kosslyn, Ball & Reiser 1978). Time to scan between landmarks on a memorized map rises linearly with distance. [K]
- **The imagery debate.** Depictive representations (Kosslyn 1980; 1994) vs propositional ones (Pylyshyn 1973; 2002). Pylyshyn's critique: scanning results can reflect tacit knowledge and demand characteristics. Neural evidence (V1 engagement, retinotopy in imagery) favours a partly depictive format. [DEBATED]
- **Individual differences.** Galton (1880) was the first to survey vividness of imagery, the "breakfast-table" questionnaire, and found that some eminent scientists reported almost none (`raw/galton-1880-mental-imagery.txt`). Today's **aphantasia** (Zeman et al. 2015) is the modern counterpart. [V/K]

## 2. Categorization

| Model | Representation | Choice rule |
|---|---|---|
| Classical | necessary and sufficient features | rule |
| **Prototype** (Posner & Keele 1968; Rosch 1975) | central tendency | similarity to the prototype |
| **Exemplar: GCM** (Medin & Schaffer 1978; Nosofsky 1986) | every stored instance | summed similarity |
| **ALCOVE** (Kruschke 1992) | GCM as a network with learned dimension attention | error-driven |
| **SUSTAIN** (Love, Medin & Gureckis 2004) | adaptive clusters, recruited when surprised | competitive clusters |
| **Rational model** (Anderson 1991) | Bayesian clustering, a Chinese-restaurant prior | posterior predictive |

**GCM equations.** Distance with dimension weights $w_m$, similarity, and choice probability:

$$d_{ij} = \Big(\sum_m w_m |x_{im} - x_{jm}|^r\Big)^{1/r}, \qquad s_{ij} = e^{-c\,d_{ij}^{\,p}}$$

$$P(A \mid i) = \frac{b_A \sum_{j\in A} s_{ij}}{\sum_K b_K \sum_{k\in K} s_{ik}}$$

**Universal law of generalization** (Shepard 1987). In psychological space, generalization falls off exponentially with distance, $g(d) = e^{-kd}$. Shepard derived this from optimal inference about the extent of a consequential region. [K]

**Bayesian generalization** (Tenenbaum & Griffiths 2001). The **size principle**: each example consistent with a hypothesis $h$ has likelihood $1/|h|^n$, so a few examples quickly favour the narrowest hypothesis that fits. [K]

**Learning difficulty** (Shepard, Hovland & Jenkins 1961). Six Boolean category types over three binary dimensions: Type I is easiest, II next, III–V similar to one another, VI hardest. Difficulty tracks **Boolean complexity**, the length of the shortest logical description (Feldman 2000). [K]

**Graded structure** (Rosch 1975; Rosch et al. 1976). Typicality gradients exist; the basic level (*chair*, not *furniture* or *kitchen chair*) is the default level of naming and is the most informative per unit of effort. [K]

## 3. Analogy and relational reasoning

- **Structure-mapping** (Gentner 1983). Analogy aligns *relational structure*, not surface attributes. **Systematicity:** mappings that preserve higher-order relations win. Implemented in the structure-mapping engine (Falkenhainer, Forbus & Gentner 1989). [K]
- **Spontaneous transfer is rare** (Gick & Holyoak 1980; 1983). Given a story analogous to Duncker's radiation problem, few people apply it without a hint, while most do with one. Comparing two analogues improves transfer, through **schema induction**. [K]
- **Relational complexity** (Halford, Wilson & Phillips 1998). The number of arguments that must be related at once limits reasoning; adults handle about 4 (quaternary relations). [K]
- **Raven's matrices** (Carpenter, Just & Shell 1990). Difficulty grows with the number of rules and the WM needed to hold goals and rules. [K]
- **Binding problem for structure** (Hummel & Holyoak 1997, LISA). Role–filler binding by synchrony limits how many relations are active at once. The model predicts WM-limited analogy. [K]

## Summary of principles

1. Some mental transformations are analogue and pass through intermediate states, so their time is proportional to transformation size.
2. Categories are similarity-based with learned dimension weights; generalization decays exponentially with distance.
3. Learning difficulty tracks description length (compressibility).
4. Analogy is the mapping of relational structure, limited by how many role bindings can be held at once (about 4).
5. Transfer is rare without abstraction; comparing examples induces the abstraction.
