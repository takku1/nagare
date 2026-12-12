"""Re-evaluate saved checkpoints and reconcile training budgets, without training."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from run import ROOT, build_model, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results/weighted_plasticity")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    audited = []
    for path in sorted(args.root.glob("screen_*/result.json")):
        result = json.loads(path.read_text())
        manifest = json.loads((path.parent / "manifest.json").read_text())
        config = SimpleNamespace(**manifest["args"])
        assert result["model"] == config.model and result["seed"] == config.seed
        assert (result["steps"], result["batch"], result["train_len"], result["kv"], result["vocab"]) == (600, 16, 64, 8, 256)
        trace = [json.loads(line) for line in (path.parent / "training.jsonl").read_text().splitlines()]
        assert trace[-1]["step"] == result["steps"] and trace[-1]["loss"] == result["final_loss"]
        model = build_model(config.model, config.vocab)
        model.load_state_dict(torch.load(path.parent / "final.pt", map_location="cpu", weights_only=True))
        model.eval()
        token, sequence = evaluate(model, "mqar", config.train_len, config.seed, config)
        assert token == result["acc"]["64"]["token"] and sequence == result["acc"]["64"]["sequence"]
        assert sum(p.numel() for p in model.parameters()) == result["params"]
        state = model.state_reals() if hasattr(model, "state_reals") else model.state
        assert state == result["state"]
        # Historical sources may differ; record the gap instead of rewriting provenance.
        changed = [name for name, sha in manifest["source_sha256"].items()
                   if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != sha]
        audited.append({"directory": path.parent.name, "result": result,
                        "checkpoint_replay_matches": True,
                        "current_sources_differ_from_training_manifest": changed,
                        "effective_params": model.effective_params() if hasattr(model, "effective_params") else result["params"]})
    output = args.output or args.root / "audit.json"
    output.write_text(json.dumps({"status": "checkpoint_replay_verified", "rows": audited,
                                  "scope": "same deterministic held-out set as the screen; not a fresh-seed confirmation"}, indent=2), encoding="utf-8")
    print(f"{len(audited)} checkpoints and training budgets reconciled: {output}")


if __name__ == "__main__":
    main()
