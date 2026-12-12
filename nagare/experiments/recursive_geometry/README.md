# Actual Nagare recursive-query experiment

Read the [specification](../../../docs/current/Nagare-Recursive-Geometry-Spec.md) and [completed findings](../../../docs/current/Nagare-Recursive-Geometry-Findings.md).

This is an experimental subclass of the real sparse recurrent Nagare medium. It does not modify the core or its arm registry. Continuous tests disable NOW/symbol recommit; existing N5k checkpoint sensitivity retains them. Existing benchmarks are never overwritten.

From `Z:\ldgn`:

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
py nagare/experiments/recursive_geometry/test_local.py
py nagare/experiments/recursive_geometry/run.py --output nagare/results/recursive_geometry/reproduction
```

The full command trains fresh weights and evaluates the corrected implementation. It writes only to the chosen experiment output directory; use a new directory to preserve evidence. Defaults: 300 steps, 20 evaluation episodes per seed, seeds 6100–6102, one Torch CPU thread.

The published corrected evaluation reused the pilot's unchanged training weights:

```powershell
py nagare/experiments/recursive_geometry/run.py --evaluate-only-from nagare/results/recursive_geometry --output nagare/results/recursive_geometry/validated_reproduction
py nagare/experiments/recursive_geometry/audit_results.py --pilot nagare/results/recursive_geometry --validated nagare/results/recursive_geometry/validated
```

The last command audits the published artifacts and writes its companion audit/decomposition files. To audit a reproduced evaluation of the same saved weights, point `--validated` at that reproduction directory. The original pilot's G4, fresh-regime and clamp records are superseded; see the findings for the evaluation-control repairs. Original sources are preserved under `results/recursive_geometry/pilot_sources/`.

Primary outcome: shared feedback's addressing channel is active, but the prespecified acquisition-benefit criterion failed. This is not evidence of emergent primitives or a universal rejection of recursive addressing.
