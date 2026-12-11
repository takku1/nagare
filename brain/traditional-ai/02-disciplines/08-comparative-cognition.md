# Comparative cognition → traditional AI

Source: `../../comparative-cognition/` (minimal cognition, insects, vertebrates and cephalopods). Spec: CHS (continuous held slot, a ring attractor).

## Translation table

| Concept | Traditional AI equivalent | Status |
|---|---|---|
| insect mushroom body (storage) | sparse random expansion + Hebbian readout; FlyHash (Dasgupta et al. 2017) | exists |
| insect central complex ring attractor (holding heading) | RNNs trained on path integration develop ring and grid codes (Cueva & Wei 2018; Banino et al. 2018) | **emerges in trained RNNs** [K] |
| shift update by angular velocity (P-EN cells) | rotation of a phase code: RoPE, complex diagonal SSMs (LRU), oscillator RNNs | exists |
| bacterial memory without storage | stateful controllers; fixed-point integrators | trivial |
| octopus distributed control | multi-agent / modular policies; MoE | partial |
| corvid caching and planning | model-based RL; planning for future needs | partial |
| Morgan's canon (prefer the lower mechanism) | baselines and ablations; "is this just an n-gram?" controls | exists, uneven |
| anchors recalibrate drifting integrators | sensor fusion; Kalman correction; visual odometry loop closure | exists in robotics |

## What mainstream AI already shows

- **Ring attractors are what gradient descent finds** when an RNN must hold and integrate a continuous variable. No ring is built in; it emerges.
- **RoPE is a fixed shift code.** Positions are encoded by rotating query/key pairs at fixed frequencies, so relative position is a phase difference. The CHS shift by ω is the same operation with a learned, input-driven angular velocity.
- **Sparse expansion for storage** (mushroom body) improves similarity search and continual learning in ML [K].

## Where it falls short

1. **LLMs have no metric slots.** Positions, angles, quantities and times go through tokens. A held continuous variable that can be *shifted* without being rewritten is absent.
2. **Drift monitoring.** Robotics tracks integrator drift against anchors; LLM agents do not track how stale or drifted a held estimate is.
3. **Canon checks are uneven.** Many "emergent capability" claims lack the lower-mechanism control (could a simpler heuristic pass?).

## Built conventionally

**A continuous slot as a complex-valued state:**

```
h ∈ ℂ^M   (or M ring units)
hold:     h_{t+1} = h_t                         (gate closed, ω = 0)
shift:    h_{t+1} = h_t · e^{iω_t·f}            (ω_t from a small velocity head; f = per-unit frequencies)
load:     h_{t+1} = encode(x_t)                 (gate open)
read:     θ̂ = arg(Σ_k h_k)  or a learned linear readout
```

This is a diagonal complex SSM with A = e^{iω_t f} (unit modulus, so no decay). It fits directly into an LRU/Mamba-style layer: a "slot" channel whose eigenvalues are pinned to the unit circle and rotated by input. The discrete latch is the special case ω = 0.

**Drift monitor:** each continuous slot carries the time since its last anchor (load from a direct observation). The monitor head reads it, and high drift raises the probability of re-sampling (a tool call or look action).

## Benchmarks in ML form

| Test | ML version |
|---|---|
| Q1 persistence | hold a heading for 1,000 steps with noise; variance ∝ steps, no amplitude decay |
| Q2 integration | constant ω; linear θ̂ vs Σω (R² > 0.99) |
| Q3 protection | distractor inputs with gate closed; |Δθ̂| < 5° |
| CB1 heading in darkness | navigation task with occluded landmarks; compare CHS vs plain SSM vs transformer with capped cache |
| canon check | every holding claim compared against an n-gram / lookup / recency-only baseline |
