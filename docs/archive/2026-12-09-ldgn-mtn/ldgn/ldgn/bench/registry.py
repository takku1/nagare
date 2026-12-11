"""LDGN-Bench v1.0 task registry (frozen definitions, benchmarkmetrics.md §1/§8)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    version: str = "1.0"
    capability: str = ""
    priority: str = "P0"
    metric: str = "exact_accuracy"
    vocab_size: int = 0
    num_classes: int = 0


REGISTRY: Dict[str, TaskSpec] = {
    "parity": TaskSpec("parity", capability="Stateful Boolean accumulation", metric="accuracy_by_length", vocab_size=2, num_classes=2),
    "modular_8": TaskSpec("modular_8", capability="Periodic discrete computation", vocab_size=3, num_classes=8),
    "modular_13": TaskSpec("modular_13", capability="Periodic discrete computation", vocab_size=3, num_classes=13),
    "modular_19": TaskSpec("modular_19", capability="Periodic discrete computation", vocab_size=3, num_classes=19),
    "binary_add": TaskSpec("binary_add", capability="Carry propagation", vocab_size=2, num_classes=512),
    "selective_copy": TaskSpec("selective_copy", capability="Remember relevant tokens", vocab_size=48, num_classes=16),
    "mqar": TaskSpec("mqar", capability="Retrieve a stored value (multi-query pool)", vocab_size=32, num_classes=16),
    "repeated_key": TaskSpec("repeated_key", capability="Retrieve the most recent value", vocab_size=32, num_classes=16),
    "delayed_recall": TaskSpec("delayed_recall", capability="Retention over delays", vocab_size=20, num_classes=16),
    "dyck1": TaskSpec("dyck1", capability="Nested structure recognition", vocab_size=2, num_classes=2),
}

TASK_IDS: List[str] = list(REGISTRY.keys())
BENCH_VERSION = "1.0"
