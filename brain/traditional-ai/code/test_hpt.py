"""Smoke tests for hpt.py. Run: py -3 test_hpt.py   (or: pytest test_hpt.py)

These check plumbing and mechanism, not performance:
  1. shapes and gradients
  2. latch: a held slot is exactly unchanged through 64 distractors, and updates in one step
  3. lesions: storage write off, state wipe, gate stuck
  4. eviction: a higher-VoH candidate replaces the weakest slot; a low one does not enter
  5. training: loss falls on a tiny retro-cue task (no accuracy claim)
"""
import torch

from hpt import HPTBlock, HPTConfig, HPTModel, Lesions

torch.manual_seed(0)


def test_shapes_and_grad():
    cfg = HPTConfig(d=32, K=4, w=4)
    blk = HPTBlock(cfg)
    x = torch.randn(3, 12, cfg.d, requires_grad=True)
    y, st, tr = blk(x)
    assert y.shape == (3, 12, cfg.d)
    assert st.S.shape == (3, cfg.d, cfg.d) and st.H.shape == (3, cfg.K, cfg.d)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    missing = [n for n, p in blk.named_parameters() if p.grad is None]
    assert not missing, f"no gradient reached: {missing}"


def _hold_run(K, D, reload_at=None):
    cfg = HPTConfig(d=16, K=K, w=2)
    blk = HPTBlock(cfg).eval()
    T = cfg.w + 1 + D + (cfg.w + 1 if reload_at else 0)
    xs = torch.randn(1, T, cfg.d)
    ov = {t: {"entry": torch.zeros(1), "release": torch.zeros(1, K)} for t in range(T)}
    ov[cfg.w]["entry"] = torch.ones(1)          # item from t=0 reaches the window edge at t=w
    if reload_at:
        ov[reload_at]["entry"] = torch.ones(1)  # item from t=reload_at-w
    with torch.no_grad():
        _, st, _ = blk(xs, overrides=ov)
    return xs, st, cfg


def test_latch_holds_exactly_and_updates_in_one_step():
    xs, st, cfg = _hold_run(K=1, D=64)
    assert torch.equal(st.H[0, 0], xs[0, 0]), "held slot drifted under distractors"
    # update: with K=1 the reload overwrites the same slot in a single step
    reload_at = cfg.w + 1 + 64 + cfg.w
    xs, st, cfg = _hold_run(K=1, D=64, reload_at=reload_at)
    assert torch.equal(st.H[0, 0], xs[0, reload_at - cfg.w]), "update did not land in one step"
    # contrast (UNDERLYING-ANALYSIS 3.1): a fixed-lambda slot keeps lambda**D of the item
    assert 0.97 ** 64 < 0.15


def test_lesions():
    cfg = HPTConfig(d=16, K=2, w=2)
    blk = HPTBlock(cfg).eval()
    xs = torch.randn(2, 10, cfg.d)
    with torch.no_grad():
        _, st, _ = blk(xs, Lesions(kv_write_off=True))
        assert torch.count_nonzero(st.S) == 0, "storage written despite kv_write_off"
        ov = {t: {"entry": torch.ones(2)} for t in range(cfg.w, 10)}
        ov[9] = {"entry": torch.zeros(2)}
        _, st, _ = blk(xs, Lesions(state_wipe_at=9), overrides=ov)
        assert torch.count_nonzero(st.H) == 0 and torch.count_nonzero(st.R[:, 1:]) == 0
        _, st, tr = blk(xs, Lesions(gate_stuck=True))
        assert torch.count_nonzero(st.H) == 0, "gate_stuck still loaded a slot"
        assert all(torch.count_nonzero(s["release"]) == 0 for s in tr)


def test_eviction_replaces_weakest():
    cfg = HPTConfig(d=16, K=2, w=1, tau=0.5)
    blk = HPTBlock(cfg).eval()
    xs = torch.randn(1, 5, cfg.d)
    zero_r = torch.zeros(1, 2)
    ov = {
        1: {"entry": torch.ones(1), "release": zero_r},                       # x0 -> slot 0
        2: {"entry": torch.ones(1), "release": zero_r,
            "rho_slots": torch.tensor([[0.9, 0.0]])},                         # x1 -> slot 1
        3: {"release": zero_r, "rho_c": torch.tensor([0.8]),
            "rho_slots": torch.tensor([[0.9, 0.2]])},                         # x2 beats slot 1
        4: {"release": zero_r, "rho_c": torch.tensor([0.3]),
            "rho_slots": torch.tensor([[0.9, 0.8]])},                         # x3 below tau
    }
    with torch.no_grad():
        _, st, tr = blk(xs, overrides=ov)
    assert torch.equal(st.H[0, 0], xs[0, 0]), "strong slot was evicted"
    assert torch.equal(st.H[0, 1], xs[0, 2]), "weakest slot not replaced by higher-VoH candidate"
    assert tr[4]["entry"].item() == 0.0, "candidate below tau entered"


def _retrocue_batch(B, P=3, D=6, n_keys=8, n_vals=8):
    # tokens: keys 0..7, values 8..15, distractor 16, query marker 17
    keys = torch.stack([torch.randperm(n_keys)[:P] for _ in range(B)])
    vals = torch.randint(0, n_vals, (B, P)) + n_keys
    pairs = torch.stack([keys, vals], -1).reshape(B, 2 * P)
    cue = torch.randint(0, P, (B,))
    qk = keys[torch.arange(B), cue]
    target = vals[torch.arange(B), cue]
    seq = torch.cat([pairs, torch.full((B, D), 16), torch.full((B, 1), 17), qk[:, None]], 1)
    return seq, target


def test_training_loss_falls():
    cfg = HPTConfig(d=48, K=4, w=4)
    model = HPTModel(vocab=18, cfg=cfg)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(120):
        seq, tgt = _retrocue_batch(32)
        logits, _, _ = model(seq)
        loss = torch.nn.functional.cross_entropy(logits[:, -1], tgt)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
    print(f"  retro-cue loss: first10={first:.3f} last10={last:.3f} (chance={torch.log(torch.tensor(8.)).item():.3f})")
    assert last < first, "loss did not fall"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
