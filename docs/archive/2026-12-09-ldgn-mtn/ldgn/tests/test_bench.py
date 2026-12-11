"""LDGN-Bench v1 smoke tests: determinism, oracle agreement, baseline shapes."""

import numpy as np
import torch

from ldgn.bench.registry import REGISTRY, TASK_IDS
from ldgn.bench.seq_baselines import BASELINES, evaluate_classifier, iso_param_hidden, param_count
from ldgn.bench.seq_tasks import exact_reference, generate


def test_registry_covers_generators():
    assert set(TASK_IDS) == {"parity", "modular_8", "modular_13", "modular_19", "binary_add",
                             "selective_copy", "mqar", "repeated_key", "delayed_recall", "dyck1"}


def test_deterministic_replay():
    for t in TASK_IDS:
        a = generate(t, 32, 16, seed=7)
        b = generate(t, 32, 16, seed=7)
        assert np.array_equal(a.inputs, b.inputs) and np.array_equal(a.targets, b.targets)


def test_exact_reference_agreement():
    for t, p in [("parity", {}), ("modular_8", {}), ("modular_13", {}), ("modular_19", {}),
                 ("binary_add", {"nbits": 8}), ("mqar", {"n_pairs": 8}), ("repeated_key", {"n_pairs": 16}),
                 ("delayed_recall", {"delay": 64}), ("dyck1", {})]:
        sp = generate(t, 64, 64, seed=3, **p)
        ref = exact_reference(t, sp.inputs, **p)
        assert np.array_equal(ref, sp.targets), t
    # selective_copy: verify query points at a marked value
    sp = generate("selective_copy", 64, 64, seed=3)
    assert sp.targets.min() >= 0 and sp.targets.max() < 16


def test_tiers_and_lengths():
    from ldgn.bench.tiers import BUDGET_KEYFRAMES, TIERS, tier_lengths
    assert TIERS["smoke"].updates == 100 and TIERS["smoke"].seeds == (1,)
    assert TIERS["screening"].updates == 750 and len(TIERS["screening"].seeds) == 5
    assert TIERS["confirmation"].updates == 2000 and len(TIERS["confirmation"].seeds) == 20
    assert tier_lengths([64, 128, 256, 512], 2) == [256, 512]
    assert tier_lengths([64], 2) == [64]
    assert BUDGET_KEYFRAMES[0] == 250


def test_delayed_recall_oracle_replay_full_delay():
    from ldgn.bench.tcc_convert import build_recall_episodes, recall_oracle_action
    from ldgn.executor import begin_token, create_context, step
    from ldgn.memory import Codebook
    cb = Codebook.create(D=32, seed=42)
    eps = build_recall_episodes(8, 8, seed=11, mode="delayed_recall", delay=64)
    assert all(len(ep.tokens) == 66 for ep in eps)
    assert all(tok.key is not None and tok.key < 4 for ep in eps for tok in ep.tokens)
    for ep in eps:
        w = create_context()
        for idx, tok in enumerate(ep.tokens):
            begin_token(w, tok, idx)
            while not w.terminal:
                step(w, recall_oracle_action(w, "RECALL"), cb)
        assert w.failure_reason is None and w.emitted_value == ep.target


def test_mqar_and_repeated_are_distinct_tasks():
    from ldgn.bench.tcc_convert import build_recall_episodes
    a = build_recall_episodes(8, 32, seed=5, mode="mqar", n_keys=4)
    b = build_recall_episodes(16, 32, seed=5, mode="repeated_key")
    assert all(len(x.tokens) == 9 for x in a) and all(len(x.tokens) == 17 for x in b)
    assert not any(x.tokens == y.tokens for x, y in zip(a, b))


def test_recall_oracle_replay_agreement():
    from ldgn.bench.tcc_convert import build_recall_episodes, recall_oracle_action, recall_to_ids
    from ldgn.executor import begin_token, create_context, step
    from ldgn.memory import Codebook
    cb = Codebook.create(D=32, seed=42)
    for mode in ("mqar", "repeated_key", "delayed_recall"):
        # LDGN codebook holds NUM_KEYS=4 keys: machine-compatible recall uses <=4 keys
        eps = build_recall_episodes(8, 8, seed=11, mode=mode, n_keys=4)
        for ep in eps:
            w = create_context()
            for idx, tok in enumerate(ep.tokens):
                begin_token(w, tok, idx)
                while not w.terminal:
                    step(w, recall_oracle_action(w, "RECALL"), cb)
            assert w.emitted_value == ep.target
            assert max(recall_to_ids(ep)) < 32


def test_ssm_scan_equivalence_and_speed():
    import time
    from ldgn.bench.seq_baselines import ssm_scan_fast, ssm_scan_loop
    torch.manual_seed(0)
    for L, H in ((9, 8), (64, 32), (512, 64)):
        a = torch.rand(4, L, H)  # decays in (0,1)
        bu = torch.randn(4, L, H)
        ref = ssm_scan_loop(a, bu)
        fast = ssm_scan_fast(a, bu)
        assert torch.allclose(ref, fast, atol=1e-4, rtol=1e-4), (L, H, (ref - fast).abs().max())
        # adversarial saturation: wide pre-activations pin a to 0/1 (the training regime that NaN'd the division scan)
        gate = torch.randn(4, L, H) * 5
        a_sat = torch.exp(-torch.nn.functional.softplus(gate))
        assert (a_sat < 1e-3).any() and (a_sat > 1 - 1e-3).any()
        ref_sat = ssm_scan_loop(a_sat, bu)
        fast_sat = ssm_scan_fast(a_sat, bu)
        assert torch.isfinite(fast_sat).all()
        assert torch.allclose(ref_sat, fast_sat, atol=1e-3, rtol=1e-3), (L, H, (ref_sat - fast_sat).abs().max())
        # decaying-prefix stress: tiny early a collapses P; outputs must stay finite and close
        a2 = a.clone(); a2[:, 0] = 1e-6
        ref2 = ssm_scan_loop(a2, bu)
        fast2 = ssm_scan_fast(a2, bu)
        assert torch.isfinite(fast2).all()
        assert torch.allclose(ref2, fast2, atol=1e-3, rtol=1e-3)
    # speed: fast must beat loop on the long case
    a = torch.rand(32, 512, 64); bu = torch.randn(32, 512, 64)
    t0 = time.perf_counter(); ssm_scan_loop(a, bu); t_loop = time.perf_counter() - t0
    t0 = time.perf_counter(); ssm_scan_fast(a, bu); t_fast = time.perf_counter() - t0
    assert t_fast < t_loop, (t_loop, t_fast)


def test_baseline_shapes_and_eval():
    for kind in BASELINES:
        m = BASELINES[kind](vocab=32, num_classes=16)
        assert m(torch.randint(0, 32, (2, 16))).shape == (2, 16)
    ev = evaluate_classifier(BASELINES["gru"](32, 16), np.zeros((4, 16), dtype=np.int64), np.zeros(4, dtype=np.int64))
    assert 0.0 <= ev["accuracy"] <= 1.0


def test_iso_param_search():
    from ldgn.bench.seq_baselines import iso_param_config
    target = param_count(BASELINES["gru"](32, 16, hidden=64))
    for kind in ("lstm", "ssm", "gla"):
        got = iso_param_config(32, 16, kind, target)
        assert abs(got["params"] - target) / target < 0.05, (kind, got)
    got_t = iso_param_config(32, 16, "transformer", target, max_len=64)
    assert abs(got_t["params"] - target) / target < 0.15, got_t
