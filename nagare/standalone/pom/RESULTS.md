# POM standalone smoke test

The corrected lattice acquired and preserved demonstrated phase patterns. Static detuning helped at high separation, with a pronounced retention dip at intermediate separation. A bounded frequency controller lifted the worst observed joint score from **0.507 to 0.627** among cross-coupled writing arms. Explicit isolation achieved **1.000** on the same test. Frequency adaptation failed to rescue acquisition when structural writes were disabled. The Adler control contradicted the exponential claim, and the composition control produced clean intermodulation with zero information about operation order.

## Setup and metrics

Run from the repository root with Python 3.12 and NumPy. Omit the output argument to print JSON or choose a new path to retain the recorded run.

```powershell
py -3.12 nagare/standalone/pom/smoke.py --output nagare/standalone/pom/results.json
```

[Runner](smoke.py) · [Raw results](results.json)

The recorded run took 21.3 seconds. It ran 270 trajectories across five paired seeds, six initial detunings and nine arms. Each trajectory used 128 oscillators in two specified 64-node rings, 300 steps of A demonstrations, then 550 steps of B demonstrations with one-to-one cross-ring interference. A and B are edge-offset identification tasks. Demonstrations provide the desired edge differences. Membership, the switch time and which ring can change frequency are supplied by the experiment. Phase starts independently of the target. All arms share the same seeds and phase-error tolerance of 0.2 rad.

Old and new accuracy average the final 200 steps. Old floor is the lowest mean over any 50-step window after the switch. The joint floor takes the smaller of old floor and final new accuracy for each trajectory, then the minimum across trials. Acquisition latency measures the first crossing of 80% edge accuracy while the target is taught. Missing crossings are recorded as `-1`. The primary objective is to maximize the joint floor, with acquisition latency, frequency budget and cost reported separately. The fast controller setting and its error threshold were chosen during development, and the same seeds were used to assess them.

## Preservation and acquisition

| Static detuning | Corrected static old / new | Fast controller old / new | Static / fast joint floor | Fast final commanded / observed gap |
|---:|---:|---:|---:|---:|
| 0.0 | .822 / .809 | .905 / .905 | .750 / .785 | .603 / .046 |
| 0.4 | .865 / .867 | .880 / .883 | .797 / .670 | .764 / .112 |
| 0.8 | .673 / .668 | .821 / .815 | .507 / .627 | 2.315 / 1.866 |
| 1.6 | .880 / .876 | .908 / .907 | .785 / .826 | 2.099 / 1.911 |
| 3.2 | .978 / .975 | .978 / .975 | .969 / .969 | 3.202 / 3.085 |
| 6.4 | 1.000 / 1.000 | 1.000 / 1.000 | .999 / .999 | 6.400 / 6.334 |

Accuracy and gap columns average five seeds. Observed gap is the difference of mean ring angular velocities over the last 200 steps. The controller improved the joint floor at 0.8, worsened it at 0.4, and helped at zero initial detuning even though the achieved separation there was small. This leaves transient dynamics and locking effects as possible explanations for part of the gain.

| Arm | Joint floor across detunings | Latest first B crossing among successful runs, steps |
|---|---:|---:|
| Positive offset sign with continuous decay | .000 | No crossings |
| Corrected offset sign with continuous decay | .266 | 442 |
| Corrected sign, gated retention, static frequency | .507 | 358 |
| Corrected sign, gated retention, slow controller | .542 | 511 |
| Corrected sign, gated retention, fast controller | .627 | 275 |
| Structural writes off after switch, static or fast | .109 | No crossings |
| Isolated rings with writes on | 1.000 | 101 |
| No within-ring coupling | .001 | No crossings |

At zero detuning, the corrected sign increased pre-switch A from .000 to 1.000. Gating the decay increased final A from .381 to .822 and retained mean A coupling of .956 versus .164 with continuous decay. With post-switch writes off, final A was .774 with static frequency and .785 with the fast controller at detuning .8. Final B was .188 and .186, respectively. This write ablation freezes learned A and blocks new B writes. It probes whether frequency adaptation can substitute for new structural learning.

## Math and discriminating controls

- **Offset stability.** With demonstrated phase difference d and offset phi, define e = d + phi. The supplied update has positive linear slope gamma/tau_K at zero error. The corrected update is `dphi/dt = -gamma * g * sin(d + phi)/tau_K` with teaching gate g. Zero error is locally stable for a fixed target.
- **Inactive retention.** Without co-activation the literal update gives `K(T) = K(0) exp(-beta * T/tau_K)`. The corrected update is `dK/dt = g * [alpha * max(0, cos(e_live)) - beta * K]/tau_K`. Here e_live is the current coupled edge phase error. Closing the gate freezes the edge. Competing tasks on the same edge would still need an allocation policy.
- **Detuning.** For `dpsi/dt = D - K sin(psi)` and D > K > 0, the time average weights phases by `1/(D - K sin(psi))`. A revolution takes `2 pi/sqrt(D^2 - K^2)`, so the mean of sin(psi) is `(D - sqrt(D^2 - K^2))/K`, asymptotic to `K/(2D)`. Quadrature agreed within 1.7e-16. Fitting the six smallest D/K values and predicting the remaining four gave log-RMSE **3.165 exponential** and **0.249 power-law**. The lattice sweep measures accuracy under adaptive dynamics separately.
- **Controller.** The corrected probe adds `dt * rate * max(0, mean absolute A edge error - 0.1)` to the B gap, capped at 3.2 above its starting value. The rates are 4.0 and 0.4. The mismatch uses stored A offsets. The controller knows the conflict window and the movable ring, and applies one shared gap update. Decentralized allocation and arrival-rate limits remain open.
- **Phase representation and causal persistence.** The companion trajectory under a global shift agreed within 6.4e-13 rad with the same slow coefficients. At initial detuning .8, the fast controller gave .856 A accuracy after a shared random phase perturbation and 150 steps of recovery, versus .275 after removing A's stored ring couplings. This demonstrates a causal role for learned couplings in restoring the supplied pattern under that intervention.
- **Composition.** Multiplying two pure tones generated sum and difference peaks of .500, with all other bins below 4.6e-16. Swapping the tones gave identical features. The optimal balanced order-blind prediction for (2(x+3)) and (2x+3) has RMSE 1.5. The hand-coded ordered affine reference reached zero. This is a controlled counterexample to using the combination peak itself as functional composition. The code does not measure spontaneous lattice intermodulation or test an order-aware oscillator readout.
- **Nonoscillatory storage.** A 128-real direct store scored .219 / 1.000 under overwrite and 1.000 / 1.000 with two explicit slots using the same elementwise tolerance on independently generated values. Its capacity matches the count of offset scalars only. The lattice carries additional state and has a dynamical retrieval path. This is a control for the value of partitioning, with a simpler observation and retrieval problem.

## Compute economics

| Active nodes | Literal edge evaluations | Hard-gated edges | Median literal / hard-gated μs |
|---:|---:|---:|---:|
| 128 | 1,024 | 1,024 | 7.65 / 7.70 |
| 64 | 1,024 | 476 | 7.68 / 4.37 |
| 32 | 1,024 | 220 | 7.66 / 2.86 |
| 16 | 1,024 | 92 | 7.68 / 1.91 |

These are five timed blocks of the sparse phase-coupling kernel with a fixed, contiguous active subgraph and a full-size output. The 16-node case used about 4× less kernel time. The mask was compacted outside timing. The original phase update evaluates edges regardless of amplitude. Hard gating changes the dynamics. Its effect on accuracy and recovery, dynamic mask maintenance, full-step cost and scaling with mode count remain open.

## Comparison with recorded project metrics

| Project reference | Recorded result | Standalone comparison |
|---|---|---|
| Nagare N5k A2 consolidation | A relearned to 1.00. Final B was .63 with writes and .03 with writes disabled during A2. | POM disables writes during first acquisition of B, with A as the preserved pattern. Frequency adaptation improved A slightly at .8 while B stayed near .19. A matched A→B→A benchmark is needed for an A2 comparison. [Research record](../../../docs/current/Nagare-Research-Record.md#iteration-10-2026-12-12-consolidation-probe--a2-with-writes-disabled) |
| Nagare hard MQAR | N8w reached 79.834% token / 0% sequence accuracy. N5k degree 72 reached 100% / 100% at the same 280,838 parameters. | POM reports local edge accuracy on demonstrated patterns and has no MQAR token, exact-sequence or matched-budget throughput result. [Capacity results](../../../docs/current/Nagare-Capacity-Results.md) |
| UCA phasor binding | Rev13.1 GX binding4 .997 vs .414 best conventional and .547 after phase scrambling. | POM verifies phase equivariance and coupling-dependent recovery. It has no recall or variable-binding score. [Rev13.1 confirmation](../../../docs/archive/2026-12-11-uca-reports/UCA-Rev13.1-Confirmation-Report.md) |
| UCA composition and bilinear control | Rev14 composition initially .51–.65. The query-register variant reached .988–1.000 on development substrate tasks. A bilinear control reached .97–.99 binding. | The POM swap control exposes the ordering ambiguity in a symmetric spectral feature. UCA's explicit query state provides a mechanism to compare on a common ordered task. [Rev14 development](../../../docs/archive/2026-12-11-uca-reports/UCA-Rev14-Development-Report.md) |
| Nagare recursive geometry | G0/G3 new-task MSE .23814/.24404 at phase 2, with target energy .30571. An explicit affine phase oracle fit to numerical precision after three identifying demonstrations. | POM's zero-error ordered affine reference uses known transforms. Learning or transferring them would require a fitted readout and a shared held-out test. [Recursive geometry findings](../../../docs/current/Nagare-Recursive-Geometry-Findings.md) |

The probe supports demonstration-driven phase locking and recovery on preallocated rings. It leaves autonomous organization, shared-node allocation, generalization, band capacity, novelty detection, matched computational competition and subjective experience unmeasured. Its strongest observed preservation control was structural isolation at zero separation. A shared-node follow-up would need autonomous allocation, a matched nonoscillatory control, an ordered held-out task and constraints on bandwidth and compute before comparing joint floors.
