# Nagare — Refactor Plan

Repo: `takku1/nagare` (private; read via the GitHub API at `main`, 2026-12-11). All line counts are for the tree as of that read.

## 1. What nagare is

Nagare is the research testbed for the Reflexive Dynamical Medium (RDM) theory: a small recurrent model whose state is activity `z` on N scalar units plus fast synapses `S` on a constant-degree sparse graph, trained by a normalized delta rule, with a learned "now-key" gate that can hold and release one item. The live code pits successive design arms (N0–N8, all flags on one class, `Nagare` in `rdm/core.py`) against the dense reference implementation (`rdm/medium.py`, arms A0–A3/DFO) and matched GRU/LSTM/Gated-DeltaNet/Transformer baselines, on a synthetic task suite (binding, reselection, composition) and industry benchmarks (S3/A5/S5 group word problems, MQAR). The discipline around it is unusually strict: dev seeds 100–102 are never evidence, confirmatory seeds 200+ require a preregistration naming the code hash, and parity with the dense reference is test-enforced. `brain/` is a sourced neuroscience/philosophy text corpus the theory cites; `archive/` and `docs/archive/` are the frozen predecessor lines (UCA, LDGN, MTN, DFO).

## 2. Health snapshot

**The live package is small and, in the places that matter, well-built.** `nagare/` is 23 Python files, 3,666 lines total:

| file | lines | role |
|---|---|---|
| `rdm/probes.py` | 478 | causal probes + shared train loop |
| `rdm/medium.py` | 477 | dense reference (parity source) |
| `rdm/core.py` | 392 | the sparse core, arms N0–N8 |
| `rdm/tasks.py` | 303 | task suite registry |
| `tests/test_core.py` | 249 | parity / invariant tests |
| `experiments/unified.py` | 209 | joint harness, confirmation entry point |
| `experiments/suite.py` | 197 | gate suite / smoke mode |
| everything else | ≤163 each | bench, protocol, stats, baselines, diagnostics |

**Genuinely fine — do not touch on general principles:**

- The test suite is the right kind: 36 tests across `test_core.py` (17), `test_medium.py` (13), `test_tasks.py` (6), all invariants and equivalences — forward/gradient parity between core and medium for 5 arm pairs, slot-set exactness, gated overwrite exactness, no-oracle-at-evaluation, N4/N6 "starts as the previous arm" identity tests, swap-twin integrity. This is what makes any refactor below safe to attempt.
- Zero TODO/FIXME/HACK markers in the live tree.
- `bench/speed_probe.py` already exists as a determinism oracle ("a faster candidate must reproduce the same numbers") — the verification hook several refactors need is already built.
- The confirmation guard in `experiments/unified.py` (seed ≥ 200 refuses without `NAGARE_HELD=conf` + a preregistration containing the code hash + the frozen schedule) is enforced in code *and* covered by a subprocess test. Rare and good.
- Documentation discipline: `docs/STATUS.md` records refuted arms with reasons; module docstrings state what was removed and why, with measurements.

**The repo around the package is not fine:**

- 2,034 tracked files, ~42.9 MB — for 3,666 lines of live code.
- `nagare/results/` holds **797 tracked files, 30.2 MB**: 356 checkpoint `.pt` files (22.4 MB), 277 `.log`, 109 `.err`, 1 GIF (4.8 MB), 1 MP4 — and only 49 `.jsonl` files, which are the actual evidence `experiments/report_tables.py` reads. `.gitignore` covers `__pycache__`/`.env`/`.venv` and nothing under `results/`.
- `docs/` is 495 files and `archive/` 308, almost all frozen history (fine as history — see §4).
- No `pyproject.toml`, no `setup.py`, no `requirements.txt`, no `__init__.py` anywhere. Imports are bare `rdm.*` / `bench.*` namespace packages, and **12 files** open with the same `sys.path.insert(0, ...)` boilerplate (every experiment, both bench scripts, all three test files).
- Longest functions: `Medium.__init__` 113 lines, `Nagare.__init__` 103, `Medium.step` 96, `unified.main` 95, `probes.intermediate_transplant` 76, `Nagare.step` 61. Big, but they are flag-configuration and arm-dispatch code, not tangled logic (see §4 before reaching for the knife).

## 3. Refactor candidates, ranked by value ÷ effort

### R1 — Stop tracking run outputs (repo hygiene)
- **Location:** `nagare/results/` (797 files, 30.2 MB of the 42.9 MB repo); `.gitignore`.
- **Problem:** Checkpoints, stdout/stderr logs, and figure binaries are committed as if they were source. 356 `.pt` checkpoints alone are 22.4 MB. Every clone, `git status`, and diff pays for artifacts that the JSONL rows already summarize.
- **Move:** Add `nagare/results/**/*.pt`, `*.log`, `*.err`, `logs/`, `figures/` to `.gitignore`; `git rm --cached` the same set. **Keep the 49 `.jsonl` files tracked** — they are the evidence base (`report_tables.py` reads `suite_dev.jsonl`, `compose.jsonl`, `report_probes.jsonl`, `unified.jsonl`, `bench.jsonl`). Keep the files on disk; only untrack them.
- **Risk/effort:** Low / ~1 hour. Only failure mode is untracking a JSONL by an over-broad glob — verify with `report_tables.py` still producing the core-report tables afterward.

### R2 — One training loop (four copies of the same skeleton)
- **Location:** `rdm/probes.py:33` `train()`, `rdm/protocol.py:16` `train_fade()`, `experiments/unified.py:89` `train_on()`, `experiments/compose.py:44` `train()`. (`bench/run.py`'s loop is a fifth, but it is genuinely different — AdamW + LR schedule + `forward_seq` token tagging — leave it.)
- **Problem:** Four implementations of the identical skeleton — `manual_seed(seed)`, `Generator(seed)`, filter `requires_grad`, Adam, cross-entropy, `clip_grad_norm_(…, 1.0)`, step — differing only in the teacher/fade hook and in bookkeeping. The bookkeeping has already diverged: `probes.train` returns a dict with `k = min(50, steps // 4)` loss windows; `compose.train` returns a bare tuple with hard-coded `sum(losses[:50]) / 50`. Any change to the training contract (clip value, optimizer, seeding) must currently be made four times, and the git history shows audit-fix commits doing exactly that kind of sweep.
- **Move:** Extract one `train_loop(model, batch_fn, steps, seed, *, lr, batch, step_hook=None)` into `rdm/protocol.py` (the protocol module is the natural owner — it already owns the canonical schedule), where `step_hook(i, x, y)` returns an optional forward hook and owns `now_fade`. The four call sites become thin adapters preserving their current return shapes.
- **Risk/effort:** Medium / half a day. The danger is silent: changing the order of RNG consumption changes every downstream result and quietly breaks comparability with recorded rows. **Gate:** before touching anything, capture golden trajectories — `bench/speed_probe.py` output plus fixed-seed 200-step loss curves from each of the four current loops; after the refactor, require bit-identical (or 1e-6) trajectories per adapter. If an adapter can't be made trajectory-identical, leave that one alone and say why.

### R3 — Quarantine the dead code (uncalled probes, an unimported module, an unreachable branch)
- **Location:** `rdm/stats.py` (94 lines); `rdm/probes.py` `basin()` (51 lines), `latent()` (54), `pathway()` (36), `tag_margin()` (~10); `experiments/suite.py` confirm branch.
- **Problem, with receipts:**
  - `rdm/stats.py` has **zero importers** in the live tree. Worse, its docstring claims the functions are "unit-tested against fixtures … (tests/test_analysis15.py)" — that file does not exist in this package; it lives in `archive/osc/tests/`. The docstring is currently false.
  - `basin`, `latent`, `pathway`, `tag_margin` have **zero callers** in the live tree. `basin` and `latent` are also silently Medium-only: they call `model.fast(...)`, read `model.w_g` / `model.a_star`, and treat state slots 3–4 as `m`/`abar`. `Nagare` has no `fast` method, so `basin(Nagare…)` is an `AttributeError` waiting for whoever tries it. The shared-probes framing in the module docstring overstates what these functions are.
  - `experiments/suite.py`: the `confirm` mode exits unconditionally with "superseded schedule" — the preregistration checks written directly below that `sys.exit` are unreachable, and the module docstring still advertises `confirm --prereg F` as a working entry point.
- **Move:** Move `stats.py` and the four uncalled probes to `archive/` alongside the code that used them (the repo's own convention), or delete them outright — they are in git history either way. Delete the unreachable suite.py branch and the `confirm` entry from `MODES`/docstring, or restore the mode; don't keep both the exit and the checks. If Dillon wants `stats.py` kept for interactive use, the minimum honest fix is correcting the docstring and adding the fixture tests to `tests/`.
- **Risk/effort:** Low / ~1 hour. These paths are uncalled from live code; `pytest` + `suite.py smoke` prove nothing regressed.

### R4 — The teacher window is implemented three times, and two copies disagree
- **Location:** `rdm/medium.py` `Medium.oracle_window()` (canonical), `experiments/compose.py:31` `teacher()`, `experiments/unified.py:76` `teacher()`.
- **Problem:** `unified.teacher` = `oracle_window` + an operator window. `compose.teacher` re-implements *both* parts by hand — and its query window uses `(x == QUERY).float().argmax(1)`, i.e. a window after the **first** QUERY only, while `oracle_window` windows after **every** QUERY. On `bindperm2g` (one QUERY) they coincide; as a reusable "teacher" they are different functions wearing the same name. This is the standard duplication failure mode: not wasted lines, a hidden semantic fork in a training-critical component.
- **Move:** One `teacher_window(x, k, *, after_first_op=False)` in `rdm/protocol.py`, built on `oracle_window`, with the first-vs-every-query choice as an explicit parameter. `compose.py` and `unified.py` both call it.
- **Risk/effort:** Low–medium / ~1 hour. Behavior-preserving for both current call sites (compose trains only on single-QUERY tasks; unified keeps every-QUERY). Verify with a unit test asserting the new helper reproduces both old outputs on their respective task distributions — write the test from the *old* code before deleting it.

### R5 — Three `make()` factories, three incompatible arm-spec grammars
- **Location:** `experiments/unified.py:40` `make(arm, units, deg)`, `experiments/suite.py:57` `make(arm)`, `bench/run.py:86` `make(spec, vocab, out)`.
- **Problem:** The same job — name → model — with three grammars: unified takes `N5k` / `GRU:64` / `GDN:64:32:2`; suite additionally accepts Medium arms and the `-frozen` suffix; bench takes `N5k:128:d16` (units + degree packed into the spec), `LSTM:H`, `TF:d:layers` — arms that exist nowhere else. Result rows record these strings, so the grammars are a de facto public interface that has already forked. Note also that bench's `GDNTagger` is *not* `rdm/baselines.py`'s `GDNNet` with a different head: it adds per-layer residual MLPs and a final LayerNorm. Two architectures share the result label "GDN" depending on which harness produced the row.
- **Move:** One factory in `rdm/` (e.g. `rdm/factory.py`): `build_model(spec, vocab, out, units=64, degree=8)` accepting the union grammar, with the three `make()`s reduced to one-line adapters so every recorded command line keeps working. Separately, rename one of the two GDN stacks (e.g. bench's becomes `GDN-T`) so result rows stop conflating them — or document the difference in `bench/run.py`'s docstring, which currently just says "GDN:d:dk:layers".
- **Risk/effort:** Medium / half a day. CLI compatibility is the constraint: parse identically, change nothing about construction order or seeding (`torch.manual_seed(seed)` before `make` in unified is load-bearing — initial weights are part of the seed).

### R6 — Packaging: a minimal `pyproject.toml` instead of 12 `sys.path` shims
- **Location:** repo root (no `pyproject.toml`/`setup.py`/`requirements.txt` exists); `sys.path.insert` boilerplate in all of `experiments/*.py`, `bench/run.py`, `bench/speed_probe.py`, `tests/*.py`.
- **Problem:** The package only imports when the working directory or a shim puts `nagare/` on the path. Every new script copies the shim; pytest needs it in every test file.
- **Move:** Add a minimal `pyproject.toml` declaring the `rdm` and `bench` packages (setuptools, `package-dir` at `nagare/`), `pip install -e .` once, delete the shims, run tests via `python -m pytest` and experiments via `python -m experiments.unified …` (or keep file-path invocation — it still works once the package is installed).
- **Risk/effort:** Low / ~1 hour. The one behavioral tripwire: `unified.py`'s confirmation guard hashes file *paths* relative to `ROOT` — unchanged. README command lines use `py experiments/unified.py …`; update them in the same commit.

### R7 — Rejection-sampling loop ×3 in tasks.py (do opportunistically, not standalone)
- **Location:** `rdm/tasks.py` `transform_perm_split()`, `bindperm()`, `bindperm2()`; also `rdm/tasks_base.py` is not involved.
- **Problem:** The same "over-draw a batch, filter by held-pair mask, top up until n" loop is written three times. `bindperm` and `bindperm2` differ only in the sequence layout (gap placement).
- **Move:** Extract a `_draw_until(draw_batch, keep, n)` helper *parameterized by the over-draw factor* — the three copies draw `2*need + 8` vs `4*need + 8`, so a naive dedup changes RNG consumption and therefore the actual datasets. Only worth doing with a generator-equality test (same seed → identical `(x, y)` before and after) per task.
- **Risk/effort:** Low value standalone / medium risk if done carelessly. Fold it into any future tasks.py work; don't schedule it alone.

### Minor, fix-in-passing (not worth their own commits)
- `rdm/core.py` defines module-level `QUERY = 17` and never uses it (the value lives in `tasks_base.QUERY` and as a default arg in `Medium.oracle_window`). Delete or import from one place.
- Magic `18` for OP0 in `probes.pointer_swap` / `outcomes` / `reselect_probe` (`x[:, -1] - 18`) and in `tests/test_core.py`, while `probes.intermediate_transplant` imports it properly as `OP0_`. One convention, please.
- `experiments/transplant_mid.py` `scalars()` re-implements `Nagare.stability()` plus extras; call `stability()` and add the two extra fields.
- `Nagare.__init__` annotates `dyn: bool` but `dyn` also takes `"eta"` / `"lam"` (arms N5ke/N5kl; `test_dyn_split_arms` asserts `m.dyn == "eta"`). Annotate `bool | str` so the type stops lying.
- `rdm/protocol.py`'s docstring is mangled mid-sentence ("f ramps 0 -> 1 over the first ⏎amp of training" — a literal newline ate the "r" of "ramp"). Cosmetic, but it's the canonical protocol doc.
- The token→drive line `d = self.E[xt.clamp(max=V-1)] * (xt < V)…` is copy-pasted in `core.forward`, `core.forward_seq`, `medium.forward`, and re-derived inside `experiments/release_probe.py`'s hook. A shared `_drive(x_t)` helper is a 10-minute extract; do it when next editing either model.

## 4. Explicit do-NOT-refactor list

- **`rdm/medium.py`'s flag-soup `Medium` class and its 36-entry `ARMS` registry.** Tags, leak, latch, DFO comm tracks, perturb errors — most are refuted or paused arms. That is the point of the file: `core.py`'s docstring and STATUS both say removed arms "stay reproducible in `rdm/medium.py`, which remains the reference implementation," and `Nagare.load_medium` + the parity tests depend on its exact parameter names and step order. Splitting it into subclasses or deleting "dead" arms would invalidate archived experiments and the parity harness to save nothing — nobody develops in this file.
- **`Nagare`'s one-class-many-flags design (`core.py`, 27 arms in `CORE_ARMS`).** Same reasoning: arms land weekly (N7/N8 arrived today), the registry diff *is* the review surface, state-dict compatibility with `medium.py` is test-enforced, and the flag interactions are documented at length in `__init__` comments with measurements. A config-dataclass or subclass hierarchy is churn against the project's working style.
- **The `forward(hook=...)` / `ctrl`-dict intervention protocol** shared by both models. Every causal probe (transplant, presence, basin, pathway) is built on it. Replacing it with an event system or context object touches every probe and both models for zero scientific gain.
- **`tasks.py`'s `SUITE` lambda table.** Verbose, but it is a registry, not logic; it reads exactly as it behaves.
- **`Nagare.flops_per_step()`'s hand-derived accounting.** Looks fragile; it is a reported comparison metric with ordering tests (`test_flops_and_tasks`). Rewriting it to use `FlopCounterMode` (as `probes.compute` does for Medium) would change the numbers every prior row was reported under.
- **`archive/`, `docs/archive/`, and the `brain/` corpus.** Frozen history and cited source texts. "Archived code expects its original location; copy it back to run" is a stated convention, not neglect. The 119 KB theory document in `docs/current/` is a living document by design.
- **`docs/current/Nagare-Core-Report.html`** is a committed render of the `.md` — mildly untidy, but it's linked from `docs/current/README.md` as the readable version. Leave it, or drop it in the R1 commit if Dillon doesn't use the HTML; not worth its own decision.

## 5. Suggested sequence

1. **R1 (untrack run outputs) + R3 (quarantine dead code)** — no behavior change, shrinks the surface before anything behavioral is touched. Verify: `python -m pytest tests -q` green, `experiments/report_tables.py` still emits the core-report tables, `suite.py smoke` passes.
2. **R2 (one training loop)** — the only refactor here with real scientific risk, so it goes second while the codebase is otherwise untouched, gated on golden trajectories captured from the *current* loops (`bench/speed_probe.py` + fixed-seed short runs). Bit-identical trajectories per adapter, or the adapter stays unmerged.
3. **R4 (one teacher window)** — small, and it forces an explicit decision on the first-vs-every-QUERY divergence while both behaviors are still recoverable from git. Unit test written against the old implementations first.
4. **R5 (one factory) + R6 (pyproject)** — developer-ergonomics layer; do together since both touch every entry point's first ten lines. Verify every command line in `nagare/README.md` still runs verbatim (modulo the README updates in the same commit).
5. **R7 and the minor list** — only when already editing the relevant file for another reason.

**Concrete first step:** the R1 commit. Add the `results/` artifact patterns to `.gitignore`, `git rm --cached` the 356 `.pt` checkpoints and the `.log`/`.err`/figure files (keeping all 49 `.jsonl`), and confirm `report_tables.py` output is unchanged. It takes the repo from 42.9 MB to ~12 MB of tracked content, changes no behavior, and makes every subsequent diff in this plan reviewable.

## 6. Status (2026-12-11, applied by the coding agent; claims checked against the tree first)

- **R1 done.** `.gitignore` excludes `nagare/results/**/*.{pt,log,err,gif,mp4,png}`; those files are untracked but kept on disk (356 checkpoints). The 49 `.jsonl` and 2 `.json` evidence files stay tracked. `report_tables.py` runs.
- **R3 done.** `rdm/stats.py` and the uncalled probes `basin`, `latent`, `pathway`, `tag_margin` moved to `archive/2026-12-11-nagare-pre-core/rdm_unused/`. The unreachable prereg checks in `suite.py confirm` are deleted; the mode now exits, pointing to `unified.py`.
- **Minor, done:** unused `QUERY` in `core.py` deleted; `dyn` annotated `bool | str`; `protocol.py` docstring repaired.
- **Verified:** 42 tests pass, `suite.py smoke` passes, `report_tables.py` exits 0.
- **Deferred until the running batch finishes and golden trajectories are captured:** R2 (one training loop), R4 (one teacher window, first- vs every-QUERY made explicit), R5 (one factory; rename bench's GDN stack to `GDN-T`), R6 (pyproject). These change entry points that live runs and recorded rows depend on, so each goes in with a trajectory-equality check, as the plan says.
