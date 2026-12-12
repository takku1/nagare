"""Run the declared hard-MQAR GPU controls sequentially, without duplicate runs.

Each worker is a separate process so CUDA graph memory is released between arms.
Full-budget protocol stays 3,000 steps, batch 64, 32 pairs, T=256, vocab=1024.
Existing incomplete output stops the campaign instead of duplicating its owner.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/weighted_plasticity"
RUNNER = Path(__file__).with_name("run.py")


def run(model, seed):
    tag = f"capacity_gpu_{model.replace(':', '-')}_{seed}"
    output = OUTPUT / tag
    if (output / "result.json").exists():
        print(f"retained completed result: {tag}", flush=True)
        return json.loads((output / "result.json").read_text())
    if output.exists():
        raise RuntimeError(f"Existing incomplete run needs reconciliation, not duplication: {output}")
    argv = [sys.executable, str(RUNNER), "--model", model, "--seed", str(seed),
            "--steps", "3000", "--batch", "64", "--train-len", "256", "--kv", "32",
            "--vocab", "1024", "--device", "cuda", "--cuda-graph", "--checkpoint-every", "500",
            "--output", str(output)]
    print(f"starting {tag}", flush=True)
    with (OUTPUT / f"{tag}.log").open("x", encoding="utf-8") as stdout, (OUTPUT / f"{tag}.err").open("x", encoding="utf-8") as stderr:
        flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
        completed = subprocess.run(argv, cwd=ROOT.parent, stdout=stdout, stderr=stderr, creationflags=flags)
    if completed.returncode:
        raise RuntimeError(f"{tag} exited {completed.returncode}; inspect its stderr")
    return json.loads((output / "result.json").read_text())


if __name__ == "__main__":
    plan = {"pid": os.getpid(), "python": sys.executable,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "base_jobs": [["N5k:128:d72", 100], ["N8w:128", 100], ["TF:64:2", 100],
                          ["GDNi:64:32:2", 100], ["N5k:128:d32", 100]],
            "conditional_jobs": [["N5k:128:d72", 101], ["N5k:128:d72", 102]],
            "condition": "degree-72 seed-100 token>=.999 and sequence>=.99; development selection, not confirmation"}
    plan_path = OUTPUT / "gpu_campaign_plan.json"
    if not plan_path.exists():
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    results = [run(model, seed) for model, seed in plan["base_jobs"]]
    first = results[0]["acc"]["256"]
    if first["token"] >= .999 and first["sequence"] >= .99:
        results += [run(model, seed) for model, seed in plan["conditional_jobs"]]
    (OUTPUT / "gpu_campaign_completed.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("declared GPU campaign completed", flush=True)
