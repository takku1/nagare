"""Run one model on one industry benchmark (bench/tasks.py). Identical data for every model; seeded init.

    py bench/run.py s5 N1s:128 100 [--steps 3000] [--train-len 64] [--test-lens 64,128,256] [--lr 3e-3]
    py bench/run.py mqar GDN:64:64:2 100 --train-len 64 --kv 8
Models: N1s:N / N1:N / N0:N (Nagare core arms, N units), GRU:H, LSTM:H, GDN:d:dk:layers, TF:d:layers (causal
Transformer, learned positions, 1 head as in Zoology synthetics). -> results/bench.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.tasks import IGNORE, group, lm_text, mqar, word_problem  # noqa: E402
from rdm.baselines import GDNLayer  # noqa: E402
from rdm.core import CORE_ARMS, build_core  # noqa: E402


class RNNTagger(nn.Module):
    def __init__(self, vocab, out, H, cell="GRU"):
        super().__init__()
        self.E = nn.Embedding(vocab, H)
        self.rnn = (nn.GRU if cell == "GRU" else nn.LSTM)(H, H, batch_first=True)
        self.out = nn.Linear(H, out)
        self.state = H if cell == "GRU" else 2 * H

    def forward_seq(self, x):
        return self.out(self.rnn(self.E(x))[0])


class GDNTagger(nn.Module):
    def __init__(self, vocab, out, d, dk, layers, *, retention_init=None, rank_one=False):
        super().__init__()
        self.E = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([GDNLayer(d, dk, retention_init=retention_init, rank_one=rank_one) for _ in range(layers)])
        self.proj = nn.ModuleList([nn.Linear(dk, d) for _ in range(layers)])
        self.mlp = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
                                  for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, out)
        self.state = layers * dk * dk

    def forward_seq(self, x):
        h = self.E(x)
        for layer, proj, mlp in zip(self.layers, self.proj, self.mlp):
            o, _ = layer(h)
            h = h + proj(o)
            h = h + mlp(h)
        return self.out(self.norm(h))


class TFTagger(nn.Module):
    def __init__(self, vocab, out, d, layers, max_len=1024):
        super().__init__()
        self.E = nn.Embedding(vocab, d)
        self.P = nn.Embedding(max_len, d)
        enc = nn.TransformerEncoderLayer(d, 1, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, layers)
        self.out = nn.Linear(d, out)
        self.state = float("inf")          # KV cache grows with the sequence

    def forward_seq(self, x):
        T = x.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), 1)
        h = self.E(x) + self.P(torch.arange(T, device=x.device))[None]
        return self.out(self.tf(h, mask=mask, is_causal=True))


def make(spec, vocab, out):
    kind, *a = spec.split(":")
    if kind in CORE_ARMS:            # N1s:128 or N5:128:d16 (in-degree override)
        deg = int(a[1][1:]) if len(a) > 1 else 8
        m = build_core(kind, vocab, out, int(a[0]), degree=deg)
        m.state = m.state_reals()
        return m
    a = [int(v) for v in a]
    if kind in ("GRU", "LSTM"):
        return RNNTagger(vocab, out, a[0], kind)
    if kind == "GDN":
        return GDNTagger(vocab, out, *a)
    if kind == "GDNi":
        # Initialization control, not a claim to reproduce the official implementation.
        model = GDNTagger(vocab, out, *a, retention_init=.999, rank_one=True)
        model.state += a[2] * 9 * a[1]  # causal width-4 q/k/v convolution cache
        return model
    if kind == "TF":
        return TFTagger(vocab, out, *a)
    raise ValueError(spec)


def batch(task, n, T, g, a, split="train"):
    if task == "mqar":
        return mqar(n, T, a.kv, g, a.vocab)
    if task == "lm":
        return lm_text(n, T + 1, g, split)
    return word_problem(n, T, g, task.upper())


def evaluate(m, task, T, seed, a, n=512):
    g = torch.Generator().manual_seed(50_000 + seed + T)
    x, y = batch(task, n, T, g, a, split="test")
    device = next(m.parameters()).device
    with torch.no_grad():
        p = torch.cat([m.forward_seq(x[i:i + 128].to(device)).argmax(-1).cpu() for i in range(0, n, 128)])
    lab = y != IGNORE
    tok = float(((p == y) & lab).sum() / lab.sum())
    seq = float(((p == y) | ~lab).all(1).float().mean())
    return tok, seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["s3", "a5", "s5", "mqar", "lm"])
    ap.add_argument("model")
    ap.add_argument("seed", type=int)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--train-len", type=int, default=64)
    ap.add_argument("--test-lens", default="64,128,256")
    ap.add_argument("--kv", type=int, default=8)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--out", default="bench")
    ap.add_argument("--save", default=None,
                    help="optional path prefix for torch.save of final model state (eval ablations)")
    ap.add_argument("--curve", default=None,
                    help="optional jsonl path receiving {step, loss_nats, seconds} every --curve-every steps")
    ap.add_argument("--curve-every", type=int, default=500)
    ap.add_argument("--curriculum", type=float, default=0.0,
                    help="fraction of steps over which the training length grows from 2 to --train-len (0 = off)")
    a = ap.parse_args()
    if a.task == "mqar":
        vocab = out = a.vocab
    elif a.task == "lm":
        vocab = out = 256
    else:
        vocab = out = len(group(a.task.upper())[0])
    torch.manual_seed(a.seed)
    m = make(a.model, vocab, out)
    params = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.1 if a.task == "mqar" else 0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / (0.1 * a.steps)) * 0.5 * (1 + math.cos(math.pi * min(1.0, i / a.steps))))
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    m.train()
    for i in range(a.steps):  # noqa: B007
        L = a.train_len if a.curriculum <= 0 else max(2, min(a.train_len, int(2 + (a.train_len - 2) * i / (a.curriculum * a.steps))))
        if a.task == "mqar":
            L = max(L, 4 * a.kv)
        x, y = batch(a.task, a.batch, L, g, a)
        loss = nn.functional.cross_entropy(m.forward_seq(x).reshape(-1, out), y.reshape(-1), ignore_index=IGNORE)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        if a.curve and ((i + 1) % a.curve_every == 0 or i + 1 == a.steps):
            with (ROOT / "results" / f"{a.curve}.jsonl").open("a") as f:
                f.write(json.dumps({"step": i + 1, "loss_nats": float(loss.detach()),
                                    "bits_per_byte": float(loss.detach()) / 0.6931471805599453,
                                    "seconds": round(time.time() - t0, 1)}) + "\n")
    if a.save:
        torch.save(m.state_dict(), a.save)
    m.eval()
    res = {}
    for T in (int(v) for v in a.test_lens.split(",")):
        res[T] = evaluate(m, a.task, T, a.seed, a)
    row = dict(task=a.task, model=a.model, seed=a.seed, steps=a.steps, batch=a.batch, lr=a.lr, train_len=a.train_len, kv=a.kv, curriculum=a.curriculum,
               vocab=vocab, params=params, state=getattr(m, "state", None), final_loss=float(loss.detach()),
               acc={str(T): {"token": r[0], "sequence": r[1]} for T, r in res.items()}, seconds=round(time.time() - t0))
    with (ROOT / "results" / f"{a.out}.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(a.task, a.model, f"s{a.seed}", f"params {params}", f"loss {float(loss.detach()):.3f}",
          " ".join(f"T{T} tok {r[0]:.3f} seq {r[1]:.3f}" for T, r in res.items()), f"{row['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
