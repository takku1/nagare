# Training recipe for the HPT

How a conventional team would train the Held Present Transformer, from synthetic tasks to a pretrained LLM. [SPEC]

## 1. Losses

| Loss | Target | Trains | Weight |
|---|---|---|---|
| L_LM | next token | everything | 1 |
| L_VoH | p_use label for each candidate and slot (§2) | VoH head | λ₁ ≈ 0.1 |
| L_release | 1 if the slot's content is never used again (Belady label, available offline) | release head | λ₂ ≈ 0.1 |
| L_mon | reliability head predicts whether a read from slot k gives the correct answer | monitor | λ₃ ≈ 0.05 |
| L_cost | β · Σ occ_k (slot occupancy cost) | gates | small; sets effective K |
| L_RL (optional) | task reward − slot cost; entry/release as actions | VoH + release | phase 3 only |

L_cost is the bottleneck term β·C(M) from `../../UNDERLYING-ANALYSIS.md` §1. It is what makes the model *choose* what to hold.

## 2. Where p_use comes from (the open problem, conventional answers)

`../../UNDERLYING-ANALYSIS.md` §8 names learning p_use without oracle labels as the main open problem. Conventional ML offers three routes, cheapest label first:

1. **Synthetic labels.** On generated tasks (retro-cue, future-need), the generator knows which items are queried. Exact, but only for toy data.
2. **Distillation from a full-context teacher (self-supervised).** Run a standard full-attention model on the same text. Label each token by
   - the attention mass it receives from the next T positions, summed over heads and layers; or
   - the increase in the teacher's loss over the next T positions when that token is masked.

   This is how TRIM-KV trains retention scores [V]. It turns any text corpus into VoH training data, so it is the route that scales.
3. **Reinforcement.** Entry and release are actions; reward is downstream success minus slot cost. KV Policy and ForesightKV do this for cache eviction [V]; PBWM is the brain version. Use it last, to correct the teacher's biases (a teacher with unbounded memory over-values items it could have recomputed).

**Belady labels for release are free offline.** Given a training sequence and the teacher's future attention, the furthest-next-use item is known, so release can be trained by imitation of Belady (as learned cache replacement does, Liu et al. 2020 [K]).

## 3. Phases

| Phase | Data | Trunk | New heads | Notes |
|---|---|---|---|---|
| 0. synthetic warm-up | CWM, SG-G4, DB1, AB2 generators | trainable (small model) | trainable with synthetic labels | the curriculum C0–C7 of `../02-disciplines/06-developmental.md` |
| 1. elaboration | general text | **frozen** pretrained hybrid | slot layers + VoH/release/monitor, distilled labels | no regression on the base model's capabilities |
| 2. joint | general text + long-document data (books, code repos, long dialogues) | unfrozen, low LR | continue | episodes longer than w + K·chunk so slots matter |
| 3. RL | agentic and long-horizon tasks with costly re-reads (`../02-disciplines/15-embodied.md`) | low LR | RL on entry/release | charge for tool calls so holding has value |

## 4. Curriculum details (phase 0)

- Order by control function, not difficulty: storage → hold → hold without cue → select → select without label → release → compose → regulate.
- Interleave 20% earlier-stage data.
- Fade oracle cues on a schedule (scheduled-sampling style): a "HOLD" marker token's embedding is scaled from 1 to 0 over the stage.
- Log Δ\* on DB1 at every checkpoint; the jump to Δ\* = ∞ marks when latched holding appears.

## 5. Hyperparameters that are really controls

Gate temperature, τ, release bias, β₀, the surprise gain (a, b), the occupancy cost β and the window w are the HPT's regime parameters. Report every result with a sweep over them, not at one setting (`03-regimes-as-hyperparameters.md`).

## 6. Baselines (always run under the same parameter and memory budget)

1. full-attention transformer (unbounded cache: the ceiling on recall, not on bounded memory);
2. the same transformer with a capped KV cache and H2O / SnapKV eviction;
3. the same with TRIM-KV-style learned eviction [V];
4. Gated DeltaNet + SWA hybrid with no slots (EL rung L1–L2);
5. RMT-style memory tokens without VoH/release/monitor;
6. Titans-style surprise-gated memory.

The HPT claim is only interesting if it beats 2–6 at matched memory, on the tasks where `brain/` says presence is needed (no key at use time, costly re-sampling).
