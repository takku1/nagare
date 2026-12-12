"""Regenerate the development capacity table from raw completed benchmark rows.

Run from any directory: py nagare/bench/capacity_report.py
Missing rows are unreported, never inferred failures. No model runs are launched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["TF:64:2", "GDN:64:32:2", "GDNi:64:32:2", "N1k:128", "N5k:128",
          "N5k:32:d30", "N5k:64:d16", "N5k:256:d4", "N5k:128:d16",
          "N5k:128:d32", "N5ke:128", "N5kl:128", "N7:128",
          "N7a2:128", "N7a8:128", "N8:128", "N8s:128", "N8w:128", "N5k:128:d72"]


def render(source: Path) -> str:
    rows = []
    records = []
    for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        records.append((json.loads(line), f"bench.jsonl row {number}"))
    for path in sorted((ROOT / "nagare/results/weighted_plasticity").glob("capacity_*/result.json")):
        records.append((json.loads(path.read_text(encoding="utf-8")), path.parent.name))
    for row, evidence in records:
        if (row.get("task") == "mqar" and row.get("steps") == 3000
                and row.get("train_len") == 256 and row.get("kv") == 32
                and row.get("vocab") == 1024 and row.get("lr") == .003
                and row.get("curriculum", 0) == 0 and row.get("batch", 64) == 64
                and "256" in row.get("acc", {})):
            row["_evidence"] = evidence
            rows.append(row)
    lines = ["# Capacity batch: completed development results", "",
             "Generated from `nagare/results/bench.jsonl` and completed `nagare/results/weighted_plasticity/capacity_*/result.json` by `py nagare/bench/capacity_report.py`.", "",
             "MQAR: 32 pairs, train/test length 256, vocabulary 1,024, 3,000 steps, lr 0.003, no curriculum.",
             "Development results only. Missing rows mean unreported, not failed; this table does not establish whether a process is running.", "",
             "Historical benchmark rows omit batch size; the saved capacity launch commands use the default 64. New campaign rows explicitly record batch=64.", "",
             "| Model | Seed | Parameters | Token accuracy | Sequence accuracy | Backend | Evidence |",
             "|---|---:|---:|---:|---:|---|---|"]
    for model in MODELS:
        matches = [r for r in rows if r["model"] == model and r["seed"] in (100, 101, 102)]
        for row in matches:
            acc = row["acc"]["256"]
            backend = row.get("device", "cpu") + (" graph" if row.get("cuda_graph") else "")
            lines.append(f'| {model} | {row["seed"]} | {row["params"]:,} | {acc["token"]:.3%} | {acc["sequence"]:.3%} | {backend} | {row["_evidence"]} |')
        if not matches:
            lines.append(f"| {model} | 100 | — | unreported | unreported | — | — |")
    lines += ["", "Each completed raw row is retained, including repeats; no best-run selection is applied.",
              "Historical state counts are omitted because earlier rows predate the previous-drive accounting fix.",
              "Degree sweeps also change fast-state size; changing N changes parameter count. These are not equal-budget architecture comparisons.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "nagare/results/bench.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/current/Nagare-Capacity-Results.md")
    args = parser.parse_args()
    args.output.write_text(render(args.source), encoding="utf-8")
    print(args.output)
