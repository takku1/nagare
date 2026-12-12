# Consistent plasticity and capacity campaign

The objective remains broad benchmark improvement in the sparse Nagare medium,
including recall, state tracking and reusable composition. The live derivations,
results and unresolved claims belong in [theory D5–D12](../../../docs/current/Nagare-RDM-Theory.md).
This directory contains runnable experiments, not a replacement theory or a new
production reference.

`N8w` makes the ordinary write and inverse-curvature update use the same accepted
observation weight, and evaluates the residual after retention. `N8wg` changes
only confidence weighting; `N8wr` changes only the residual. `N8wf` additionally
forgets confidence with retention. `N8legacy` disables both corrections for a
trajectory-parity control. NOW retains its original overwrite. Only the local
ordinary quadratic minimizer is proved; the whole recurrent model is not a batch
least-squares solver.

From the repository root:

```powershell
$env:NAGARE_THREADS='1'
py -m pytest nagare/tests -q
py nagare/experiments/weighted_plasticity/verify.py
py nagare/experiments/weighted_plasticity/run.py --model N8w:128 --seed 100 --output nagare/results/weighted_plasticity/reproduction_N8w_100
py nagare/experiments/weighted_plasticity/audit.py
```

Use a new output directory. The runner refuses to overwrite an existing one.
Each model has its own slow weights and optimizer, with deterministic common
training data per seed. Defaults are the **600-step acquisition screen**, batch
16, 8 pairs, length 64, vocabulary 256. They differ from the full benchmark's
3,000 steps and batch 64. `audit.py` reconciles the original `screen_*` directories
and replays their saved checkpoints on the same deterministic evaluation set;
this is not a new-seed confirmation or a longer-training comparison.

For the full hard-MQAR budget:

```powershell
py nagare/experiments/weighted_plasticity/run.py --model N8w:128 --seed 100 --steps 3000 --batch 64 --train-len 256 --kv 32 --vocab 1024 --checkpoint-every 500 --output nagare/results/weighted_plasticity/reproduction_hard_N8w_100
```

N8w:128,d8 and N5k:128,d72 both use **9,472 dynamic reals** and the same allocated
parameter count. The latter has more active slow edges; report effective
parameters as well as allocated parameters. Degree-16 N5k uses only 2,304 dynamic
reals. Covariance is not free memory and should not be ignored in comparisons.

Manifests retain source hashes, runtime versions, hyperparameters and the Git
HEAD (the working tree is dirty). Training curves and final checkpoints remain
per run. Later full runs also snapshot sources and save model/optimizer/scheduler
and RNG states every 500 steps. The first screens predate source snapshots;
their hashes and weights are retained, and the audit explicitly reports current
source differences rather than rewriting their provenance. No result is appended
to the historical benchmark log automatically.

`GDNi` is an initialization control for the local Gated DeltaNet baseline:
retention starts at .999, with the same learned gate thereafter. It uses an
algebraically equivalent rank-one transition and counts the convolution cache.
Original `GDN` behavior is unchanged. Neither implementation is claimed to be an
exact reproduction of the published training setup.

Wilderbeast runs the scalar exact-real counterexample query in
`weighted_scalar.smt2`. Chili Crisp measures `verify.py` and the isolated
`gdn_cost.py` fixture. Their retained artifacts are under
`nagare/results/weighted_plasticity/`. They check submitted obligations and local
resources; neither tool establishes benchmark superiority or mathematical novelty.
