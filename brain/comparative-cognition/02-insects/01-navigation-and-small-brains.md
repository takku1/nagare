# Insects: navigation, path integration, small-brain holding

## 1. Homing and the "sense of direction" [V]

**Lubbock (1888)** devotes a chapter to "the supposed sense of direction": how animals "find their way back, after having been carried to a distance from home" (`raw/lubbock-1888-...`:13575–13583). He reports Darwin's suggestion to rotate animals in a box to test it (:13586–13590), and studies ant orientation by light.

## 2. Path integration [K]

**The behaviour.** *Cataglyphis* desert ants forage on tortuous paths, then run straight home. Displaced after the outward trip, they run the home vector from the release point (Wehner).

- **Odometry** comes from step counting: stilts and stumps change the distance run (Wittlinger, Wehner & Wolf 2006).
- **Compass** comes from polarized skylight.

**The computation.** The home vector is H(t) = −∫v(t)dt, maintained over minutes. The error accumulates (leaky integration in some models), which is why landmarks and view memory are used near the nest.

## 3. The central complex (CX): a ring attractor holding heading [K]

**Drosophila ellipsoid body** (Seelig & Jayaraman 2015; Kim et al. 2017):
- E-PG neurons form a ring with **a single bump of activity encoding heading**.
- The bump persists in darkness and moves with self-rotation (angular integration).
- Optogenetic activation shifts the bump, and it stays where it is put.
- The circuit is a **continuous attractor**: local excitation, global inhibition, and asymmetric P-EN shift neurons that rotate the bump by angular velocity.
- Connectome confirmation: Hulse et al. 2021.

**Bee path-integration model** (Stone et al. 2017): CPU4 neurons hold the integrated home vector as a distributed sinusoid in the protocerebral bridge, steered by a compass ring. Memory persists over **minutes** through recurrence.

**Scale:** the holding is done by about 50–100 neurons, a **small-network existence proof** of a persistent, updatable present.

## 4. Mushroom bodies: associative storage [K]

- Kenyon cells (about 2,000 in flies) make a sparse, high-dimensional expansion (about 5% active).
- Dopamine-gated plasticity at the KC → MBON output synapses implements valence learning. It is compartmentalized: separate dopamine neurons for different valences and timescales (Aso et al. 2014).
- **Storage**, distinct from CX holding: a separation of storage and presence *in the insect brain*.

## 5. Bees: concepts and numbers [K]

- Same/different concepts transfer across modalities (Giurfa et al. 2001).
- Numerosity up to about 4 (Howard et al. 2018: "zero" [DEBATED]).
- The waggle dance encodes direction and distance (von Frisch 1946/1967; first papers 1920s).

## Summary of principles

1. **Holding a continuous variable (heading, home vector) for minutes needs only a small recurrent ring attractor.**
2. Updating the held variable is a separate input that *shifts* the attractor (angular velocity); it does not overwrite it.
3. Storage (mushroom body, dopamine-gated) and holding (central complex, recurrent attractor) are anatomically separate even in insects.
4. Sparse expansion before associative learning reduces interference.
5. Integration error accumulates, so external anchors (landmarks) recalibrate the held state.
