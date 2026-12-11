# Proposed spec: VSA-slot (bind–hold–cleanup), with systematicity tests

**What it is.** A slot whose content is a hypervector. Entry goes through cleanup into a codebook attractor, and held items can be bound and unbound. It gives the HPM compositional content.

## Definition

- **Codebook:** C = {c_1, …, c_M} ⊂ {±1}^d, with d ∈ {256, 1024}.
- **Binding:** a ⊛ b = a ⊙ b (MAP, elementwise); unbinding is the same operation, since bipolar vectors are their own inverses.
- **Bundling:** sign(Σ).
- **Cleanup:** c* = argmax_i ⟨x, c_i⟩. As an attractor: a Hopfield update over the codebook.
- **Slot entry:** h ← cleanup(x) when the gate is open (a = 1); held unchanged when a = 0.
- **Structured holding:** one slot holds a bundle of role–filler pairs, h = sign(Σ_j r_j ⊛ f_j).
- **Querying role r_j:** cleanup(h ⊛ r_j) gives f_j.

## Properties to verify

- **V1 Capacity:** query accuracy vs number of bundled pairs N follows the theory (Frady et al. 2018).
- **V2 Systematicity:** pairs never seen together are bound and queried with the same accuracy as seen pairs.
- **V3 Protection:** with the gate closed, a held bundle is unchanged under distractor input (exactly, by construction).
- **V4 Composition:** chain queries (unbind → cleanup → unbind) follow p^k, with p from V1.

## Smoke tests (standalone NumPy)

1. **S1 Capacity.** d = 1024, M = 64. Accuracy vs N = 1…40. **Pass:** monotone decline; the 50% point within ±30% of theory.
2. **S2 Systematicity.** Choose 8 roles and 8 fillers; "train" nothing (VSA needs no training). Test all 64 combinations. **Pass:** held-out combinations equal seen ones at the same N.
3. **S3 Chain.** k-step dereferencing. **Pass:** log accuracy is linear in k, with slope log p.
4. **S4 Nagare.** XB1 on RDM-01's S (learned TPR) against the VSA-slot reference (owned by the Nagare agent).

**Location when built:** `nagare/experiments/heldpresent/vsa_smoke.py`.
