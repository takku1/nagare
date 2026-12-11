# The binding problem, compositionality, variable binding

All [K].

## 1. The binding problem

**Perceptual binding:** which features belong together (Treisman 1996). Illusory conjunctions occur under load.

**Proposed mechanisms:**
- **Temporal synchrony** (von der Malsburg 1981; Singer & Gray 1995) [DEBATED; Shadlen & Movshon 1999];
- convergence coding;
- attention (feature integration theory).

**Variable binding in cognition:** representing *roles* (agent, patient) filled by *fillers* (John, Mary), with rapid rebinding. Hummel & Holyoak's LISA (1997) uses synchrony for analogy.

## 2. Tensor product representations (Smolensky 1990)

**Encoding:**

$$\mathbf{S} = \sum_i \mathbf{r}_i \otimes \mathbf{f}_i$$

**Unbinding** with orthonormal roles: f_j = S·r_j. With non-orthogonal roles, use dual vectors.

**Cost:** the dimension grows multiplicatively (d_r × d_f), and recursion multiplies it further.

**Relation to fast weights:** a Hebbian outer-product memory, S ← S + v kᵀ, *is* a TPR with keys as roles. Nagare's S matrix is a tensor product memory, so RDM-01's binding already uses Smolensky's scheme.

## 3. Vector symbolic architectures / hyperdimensional computing

**Operations** (Plate 1995, HRR; Kanerva 2009; Gayler 2003): vectors in high dimension d (about 1,000–10,000).

- **Binding** ⊛: circular convolution (HRR), elementwise product (MAP, bipolar), or XOR (BSC). It is dimension-preserving, and the result is dissimilar to its inputs.
- **Bundling** +: superposition, similar to its inputs.
- **Permutation** ρ: sequence and position.
- **Unbinding:** circular correlation (an approximate inverse): a ⊛ b ⊛ b⁻¹ ≈ a + noise.

**Capacity.** A bundle of N bound pairs in dimension d can be decoded reliably while N ≲ d/(2 ln(M/ε)) for M candidates and error ε (Plate 1995; Frady, Kleyko & Sommer 2018 give an exact analysis). This is the same superposition-crosstalk law as HP-D's P1.

**Cleanup memory:** an autoassociative attractor maps noisy results to the nearest stored symbol.

**Semantic pointers** (Eliasmith): compressed HRR vectors that can be "dereferenced" by unbinding. They are held in WM by attractors.

## 4. Neural-network variable binding [K]

- **Fast weights** (Ba et al. 2016; Schlag, Irie & Schmidhuber 2021): linear transformers are fast-weight programmers.
- **Slot attention** (Locatello et al. 2020): K slots compete for input features by iterative attention. **Object-centric slots** emerge.
- **Key–value memory, attention:** soft lookup, with binding by key–value pairing.
- **Compositional generalization:** improves with structured inductive biases or meta-learning (Lake & Baroni 2023). It fails in models trained on standard i.i.d. data (SCAN, COGS).

## Summary of principles

1. Systematicity needs representations with recoverable constituent structure: role–filler binding plus unbinding.
2. Outer-product (TPR / fast-weight) memories implement binding, with crosstalk growing with load.
3. VSA binding in fixed dimension gives graceful capacity N ∝ d / log M, the same superposition law as P1.
4. Cleanup attractors turn noisy unbinding into discrete symbols: a held, discrete present on top of a distributed store.
5. Slots that compete for input (slot attention) produce object-centric representations.
6. Compositional generalization must be trained or built in; i.i.d. training does not produce it.
