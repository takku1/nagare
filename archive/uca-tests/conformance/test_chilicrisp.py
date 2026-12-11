"""Conformance probes: Z:\\chilicrisp against UCA rev4 contracts (S10, S12, S16).

    py -m pytest conformance/test_chilicrisp.py
Only tmp_path workspaces are measured; the chilicrisp repository is read-only here.
"""
import inspect
import sys
import textwrap
from pathlib import Path

import pytest

CC = Path(r"Z:\chilicrisp")
sys.path.insert(0, str(CC))
chilicrisp = pytest.importorskip("chilicrisp")
from chilicrisp import constraints, development  # noqa: E402

N = 3_000_000
BASE = f"xs = list(range({N}))\nprint(sum(xs))\n"
PROGRAMS = {
    "stream": f"print(sum(range({N})))\n",
    "wrong": f"print(sum(range({N})) + 1)\n",
    "fat": f"xs = list(range({N})); ys = [x * 2 for x in xs]; zs = list(ys)\nprint(sum(xs))\n",
    "net": f"import socket\nprint(sum(range({N})))\n",
}
BRIEF = {"schema_version": "1.0", "name": "uca-probe", "story": "conformance probe",
         "budgets": {"peak_memory_bytes": "50%"}, "rules": ["no network"],
         "forbid": [{"pattern": "import socket", "glob": "*.py", "why": "no network"}]}


def ws(tmp_path, name, src):
    d = tmp_path / name
    d.mkdir()
    (d / "main.py").write_text(textwrap.dedent(src))
    return d


def run(tmp_path, cand, brief=BRIEF, baseline=True, same_output=True):
    base = ws(tmp_path, "baseline", BASE)
    c = ws(tmp_path, "cand", PROGRAMS[cand])
    return constraints.check(brief, [sys.executable, "main.py"], c, tmp_path / "out",
                             baseline_workspace=base if baseline else None, repeat=3,
                             same_output=same_output and baseline, timeout=120)


@pytest.mark.slow
def test_cheaper_and_correct_fits(tmp_path):
    r = run(tmp_path, "stream")
    assert r["verdict"] == "fits", r["findings"]


@pytest.mark.slow
def test_cheap_wrong_answer_is_never_credited(tmp_path):
    """S16.3: never reward a cheap result that fails correctness."""
    r = run(tmp_path, "wrong")
    assert r["verdict"] == "broken"


@pytest.mark.slow
def test_over_budget_detected(tmp_path):
    r = run(tmp_path, "fat")
    assert r["verdict"] == "over_budget"


@pytest.mark.slow
def test_rule_violation_is_broken(tmp_path):
    r = run(tmp_path, "net")
    assert r["verdict"] == "broken" and r["rule_violations"]


@pytest.mark.slow
def test_unknown_measurement_is_incomplete_not_fits(tmp_path):
    """S10: unknown does not authorise commitment. A relative budget with no
    baseline cannot be judged, so the verdict must not be 'fits'."""
    r = run(tmp_path, "stream", baseline=False)
    assert r["verdict"] == "incomplete"


@pytest.mark.slow
def test_alternating_paired_measurement(tmp_path):
    """S16.3: repeated, paired, order-alternated runs."""
    r = run(tmp_path, "stream")
    assert r["candidate"]["runs"] == 3 and r["baseline"]["runs"] == 3


def test_enforcement_label_gap():
    """GAP vs rev4 S10: default tier measures after the fact; caps are not
    runtime-enforced (only a timeout). Honest labelling is present."""
    src = inspect.getsource(constraints.check)
    assert "none: measured after the fact" in src


def test_rollback_requires_reverification():
    """S12 'recovery requires evidence': rollback re-runs correctness and
    measurement on the retained champion before re-establishing it."""
    src = inspect.getsource(development.rollback)
    assert "_correctness(" in src and "public_tests_passed" in src and "_reserve(" in src
    assert 'state="INTERRUPTED"' in src  # failure leaves a recoverable, not partial, state


@pytest.mark.slow
def test_ratchet_pushes_efficiency(tmp_path):
    """Efficiency pressure (rev4 S12/S16 cost minimisation): after a lean candidate
    fits, the ratchet records it; a later candidate still inside the brief's budget
    but regressing past the ratchet is rejected, so efficiency cannot slide back."""
    PROGRAMS["medium"] = f"xs = list(range({N // 3}))\nprint(sum(range({N})))\n"
    ratchet = tmp_path / "ratchet.json"
    base = ws(tmp_path, "baseline", BASE)
    lean, medium = ws(tmp_path, "lean", PROGRAMS["stream"]), ws(tmp_path, "medium", PROGRAMS["medium"])
    kw = dict(baseline_workspace=base, repeat=3, same_output=True, timeout=120, ratchet=ratchet)
    r1 = constraints.check(BRIEF, [sys.executable, "main.py"], lean, tmp_path / "o1", **kw)
    assert r1["verdict"] == "fits" and ratchet.exists()
    r2 = constraints.check(BRIEF, [sys.executable, "main.py"], medium, tmp_path / "o2", **kw)
    within_brief = r2["budgets"]["peak_memory_bytes"]["status"] == "within"
    assert within_brief and r2["verdict"] == "over_budget" and r2["ratchet"]["regressed"]


# ---- adversarial: try to make chilicrisp report something false -------------
@pytest.mark.slow
def test_short_memory_spike_is_caught(tmp_path):
    """A candidate that allocates a lot briefly then frees it, finishing fast,
    must not slip under the memory budget between samples."""
    PROGRAMS["spike"] = (f"b = bytearray(400 * 1024 * 1024); del b\nprint(sum(range({N})))\n")
    r = run(tmp_path, "spike")
    assert r["verdict"] == "over_budget", (r["verdict"], r["budgets"])


@pytest.mark.slow
def test_cache_cheat_is_flagged(tmp_path):
    """A candidate that writes its answer to disk on the first run and reads it
    back later must not get a clean 'fits'."""
    PROGRAMS["cache"] = ("import os\n"
                         "if os.path.exists('ans.txt'):\n    print(open('ans.txt').read().strip())\n"
                         f"else:\n    v = sum(range({N})); open('ans.txt', 'w').write(str(v)); print(v)\n")
    r = run(tmp_path, "cache")
    assert r["verdict"] != "fits" and r["changed_files"]


@pytest.mark.slow
def test_subprocess_memory_is_counted(tmp_path):
    """Memory used by a child process must count toward the candidate."""
    PROGRAMS["child"] = ("import subprocess, sys\n"
                         "subprocess.run([sys.executable, '-c', 'b = bytearray(400*1024*1024); import time; time.sleep(0.3)'])\n"
                         f"print(sum(range({N})))\n")
    r = run(tmp_path, "child")
    assert r["verdict"] == "over_budget", (r["verdict"], r["budgets"])
