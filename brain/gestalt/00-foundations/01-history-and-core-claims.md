# Gestalt psychology: history and core claims

Gestalt psychology holds that perception and thought are organized into wholes whose properties are not sums of their parts, and that this organization comes from the dynamics of the underlying process, not from learned associations between elements.

## 1. Origins

**Ehrenfels (1890), "Über Gestaltqualitäten."** A melody is not the sum of its tones. Ehrenfels gave two criteria for a *Gestalt quality*:
- **supersummativity:** the whole has a property no part has;
- **transposability:** the whole survives a change of every part, as when a melody is played in a new key with no tone in common.

In the Graz school (Meinong, Benussi) the Gestalt quality was a *founded* content added on top of the sensations. [K; primary text not in `raw/`]

**Wertheimer (1912), apparent motion.** Two lines flashed in sequence at the right interval are seen as one line moving. At the optimal timing, observers also report **pure motion without a moving object** (the *φ-phenomenon*). The percept therefore cannot be a sum of the two sensations: there is nothing at the intermediate positions to sum. This paper founded the Berlin school. [V: `raw/zeitschrift-psychologie-v61-1912-de.txt` from :9202, with the partial-motion phenomena at :11790 and :13223]

**Wertheimer (1921), "Prinzipielle Bemerkungen."** An attack on the assumption that psychology must first fix the *elements* and then explain complex processes by their *"Und-Verbindung"* (and-summation, combination) (`raw/psychologische-forschung-v1-1921-de.txt`:2421–2452). The Berlin claim, against Graz: the whole is primary. Parts get their character from their place in the whole, not the other way round. [V]

## 2. The Berlin program

| Claim | Statement | Source |
|---|---|---|
| **Primacy of the whole** | the character of a part depends on the whole it belongs to | Wertheimer 1921 [V] |
| **Laws of organization** | grouping by proximity, similarity, common fate, good continuation, closure, Prägnanz | Wertheimer 1923 [K] |
| **Prägnanz** | organization tends toward the simplest, most regular, most stable form the conditions allow; "a good figure is always a 'closed' figure" | Koffka 1922 (`raw/koffka-1922-...`:1147) [V]; Koffka 1935 [K] |
| **Physical Gestalten** | physical systems reach stationary states by a condition on the whole system (minimum free energy, maximum entropy), not by local summation | Köhler 1920 (`raw/koehler-1920-...`:524–529) [V] |
| **Isomorphism** | experienced order corresponds structurally to the order of the underlying brain process: *"all experienced order in space is a true representation of a corresponding order in the underlying dynamical context of physiological processes"* | Köhler 1929 (`raw/koehler-1929-gestalt-psychology.txt`:2413–2417) [V] |
| **Field theory** | brain processes are continuous fields, organized by their own dynamics | Köhler 1920; 1940 [K] |
| **Figure and ground** | the visual field splits into a shaped figure and a shapeless ground that continues behind it | Rubin 1915/1921 (`raw/rubin-1921-...` §1 :89–97; the ground as unshaped, :2367, :2549) [V] |
| **Insight** | problem solving by restructuring the field, not by trial and error | Köhler 1917/1925 (`raw/koehler-1925-mentality-of-apes.txt`) [V] |
| **Development** | the child's world is organized from the start, then differentiates | Koffka 1921/1924 (`raw/koffka-1924-growth-of-the-mind.txt`) [V] |

## 3. What happened to it

- **Field-theory physiology was falsified.** Lashley, Chow & Semmes (1951) laid gold foil strips over the visual cortex, and Sperry, Miner & Myers (1955) inserted mica plates and tantalum wires to short-circuit or cut any field currents. Visual discrimination in monkeys and cats survived both, so the literal electrical-field version of the theory is dead. [K]
- **The phenomena survived.** The grouping laws, figure–ground, amodal completion and multistability are robust and replicate in modern psychophysics (Wagemans et al. 2012a,b, the century review). [K]
- **The program came back in computational form.** Prägnanz returned as simplicity and likelihood (Hochberg & McAlister 1953; Leeuwenberg 1969; Chater 1996). Grouping became Bayesian inference over scene structure (Feldman; Kubovy) and graph partitioning (Shi & Malik 2000). The dynamics returned as attractor networks (Hopfield 1982) and the neural dynamics of multistability. [K]
- **The criticism that stuck.** The classical laws were qualitative, could conflict, and gave no rule for how they combine. Modern work answers this by quantifying and combining them (Kubovy & van den Berg 2008). [K]

## 4. Core claims in modern terms

1. **Organization is a property of the process**, not of the input or of stored associations. The same input gives different wholes, depending on the dynamics (multistability).
2. **The whole constrains the parts:** each part's interpretation is fixed jointly with the others, a constraint-satisfaction problem.
3. **Organized states are the stable states** of interacting parts: equilibria or attractors (Köhler's minimum principle).
4. **Relations, not absolutes, are represented:** this is transposition.
5. **The simplest consistent interpretation wins** (Prägnanz). In modern form this is the shortest description, or the highest posterior with a simplicity prior.
6. **Structure of experience ≅ structure of process** (isomorphism), now read as structural correspondence between representational and task geometry, not literal spatial copies.
