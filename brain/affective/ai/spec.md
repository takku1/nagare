# Proposed spec: value-of-holding relevance head (VoH-ρ), with modulator split

**What it is.** It specifies where ρ comes from, and splits RDM-01's single modulator into three functional signals.

## Definitions

**Relevance head.** ρ_t(i) = σ(f_θ(z_t, g_t, x_i)) for each candidate item i:
- z_t is the free state;
- g_t is the goal or context embedding;
- x_i is the item.

**Training target** (whichever is available):
- **(a) Supervised value of holding:** label 1 if item i is queried later in the episode, else 0. Use binary cross-entropy (BCE).
- **(b) RL / PBWM:** treat entry as an action and reward the downstream task. Train with REINFORCE or an actor-critic, with δ from the task reward:
  - a Go (enter) action is rewarded when the later recall succeeds;
  - a NoGo action is penalized when a needed item was dropped.

**Entry rule:** e_t(i) = 1 if ρ_t(i) > τ and a free slot exists (or ρ_t(i) exceeds the lowest held ρ; replace that slot).

**Modulator split:**
- **write gate:** η_t = η₀·σ(w·ε_t²), where ε is surprise. This governs the S write and is unchanged in spirit from RDM-01.
- **reset:** r_t = 1 if the unexpected-uncertainty score U_t = KL(p_t ‖ p_{t−1}) over the context posterior, or a surrogate change detector, exceeds κ. Release all slots tagged to the old context.
- **reliability:** input gain at entry, ∝ 1/σ̂²(input).

## Properties to verify

- **R1:** ρ ranks needed items above unneeded ones (AUC > 0.9 on the future-need task, AB2).
- **R2:** surprise and ρ are dissociable. High-surprise distractors get high η (written to S) but low ρ (not held).
- **R3:** release fires on context change and not on ordinary surprise (AB4).

## Smoke tests

1. **S1 Synthetic (NumPy/PyTorch, no Nagare).**
   - Episodes of 12 items, of which 3 are queried later; a cue token marks the type of item that will be queried.
   - Train an MLP ρ head with BCE.
   - **Pass:** AUC > 0.9 on held-out episodes.
2. **S2 Dissociation.**
   - Add rare high-surprise tokens that are never queried.
   - **Pass:** their mean ρ < 0.2, while their surprise is in the top decile.
3. **S3 Reset.**
   - The mapping switches at a random point.
   - **Pass:** the change detector fires within 3 steps of the switch, with a false-alarm rate < 5% per step in stable blocks.
4. **S4 Nagare.** Plug VoH-ρ into the HPM arm and run AB2 / C4 (owned by the Nagare agent).

**Location when built:** `nagare/experiments/heldpresent/voh_smoke.py`.
