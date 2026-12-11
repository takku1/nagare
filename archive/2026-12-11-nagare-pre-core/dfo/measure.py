"""Measured numbers behind spec v0.5: graph rejection counts, autograd saved-tensor bytes per arm, power table.

py dfo/measure.py  ->  results/dfo_measure.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfo import graph as G  # noqa: E402
from dfo import stats as ST  # noqa: E402
from dfo import tasks as T  # noqa: E402
from dfo.model import DFO, answer_loss  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "dfo_measure.json"


def rejections(fn, seeds):
    return [fn(seed=s, max_reject=100_000).rejections for s in seeds]


def saved_bytes(arm, B=64, L=20):
    """Bytes autograd saves for backward over one forward of length L (saved_tensors_hooks; storage deduplicated)."""
    torch.manual_seed(0)
    m = DFO(arm, G.random_graph())
    b = T.selection_batch(T.stream("train", 0), B, Ps=(4,), Ds=(16,), binding="two_token")
    u = torch.as_tensor(b.u)[:, :L]
    mk = torch.ones(B, L)
    seen = {}

    def pack(t):
        try:
            key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
            seen[key] = t.untyped_storage().nbytes()
        except Exception:
            pass
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        y = m(u, mk)
        loss = y.square().mean()
    total = sum(seen.values())
    t0 = time.time()
    loss.backward()
    return total, time.time() - t0


def main():
    torch.set_num_threads(4)
    res = {"torch": torch.__version__, "numpy": np.__version__}
    g, f = G.random_graph(), G.factorial_graph()
    res["graph_standalone"] = dict(seed=g.seed, rejections=g.rejections, sha256=g.sha256)
    res["graph_factorial"] = dict(seed=f.seed, rejections=f.rejections, sha256=f.sha256)
    seeds = range(1, 201)
    rs, rf = rejections(G.random_graph, seeds), rejections(G.factorial_graph, seeds)
    res["rejections_200_seeds"] = dict(standalone_mean=float(np.mean(rs)), standalone_max=int(max(rs)),
                                       factorial_mean=float(np.mean(rf)), factorial_max=int(max(rf)),
                                       factorial_p_accept=float(200 / (200 + sum(rf))))
    mem = {}
    for arm in ("D0", "D1", "D2", "D4", "D6"):
        b10, _ = saved_bytes(arm, L=10)
        b20, sec = saved_bytes(arm, L=20)
        per_step = (b20 - b10) / 10
        mem[arm] = dict(per_step_MiB=per_step / 2 ** 20, L140_MiB=(b10 + per_step * 130) / 2 ** 20,
                        L148_MiB=(b10 + per_step * 138) / 2 ** 20)
    res["autograd_saved_B64"] = mem
    pw = {}
    for sd in (0.05, 0.06, 0.07, 0.10):
        pw[str(sd)] = dict(n_for_80=ST.smallest_n(0.05, sd), power_n10=ST.paired_t_power(10, 0.05, sd),
                           joint_n10_at_0_05=ST.joint_power(10, 0.05, sd, sims=100_000),
                           joint_n10_at_0_075=ST.joint_power(10, 0.075, sd, sims=100_000),
                           joint_n10_at_0_10=ST.joint_power(10, 0.10, sd, sims=100_000))
    res["power"] = pw
    res["power_d1_n10"] = ST.paired_t_power(10, 1.0, 1.0)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
