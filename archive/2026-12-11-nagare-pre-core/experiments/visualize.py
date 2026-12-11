"""Time-lapse of RDM-01 doing one binding episode, plus a ladder chart from dev results.

    py experiments/visualize.py                       # trains A3s on bg4 (seed 100), renders
    py experiments/visualize.py --results dev1        # also draws the ladder chart from results/dev1.jsonl

Outputs in results/figures/: rdm01_binding.gif, rdm01_binding.mp4 (if ffmpeg), rdm01_ladder.png.
Pillow only (no matplotlib). [DEV] illustration, not evidence.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdm.medium import build  # noqa: E402
from rdm.tasks import OUT, VOCAB  # noqa: E402
from rdm.tasks_base import binding_graded  # noqa: E402

W_, H_ = 1280, 720
BG, FG, DIM = (12, 14, 22), (230, 232, 240), (120, 126, 145)
POS, NEG, ACC = (255, 150, 60), (70, 160, 255), (120, 230, 160)
FONT = lambda s: ImageFont.truetype("arial.ttf", s)  # noqa: E731
FONTB = lambda s: ImageFont.truetype("arialbd.ttf", s)  # noqa: E731


def tok_name(t):
    t = int(t)
    if t < 8:
        return f"v{t}"
    if t < 16:
        return f"k{t - 8}"
    return {16: "·", 17: "?"}.get(t, f"op{t - 18}")


def train(arm, task_P, steps, seed, units):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    m = build(arm, VOCAB, OUT, units)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(steps):
        x, y, _ = binding_graded(64, task_P, g)
        loss = torch.nn.functional.cross_entropy(m(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


@torch.no_grad()
def record(m, x):
    """Per step: z, S, |eps|, write gate, plus the final output distribution."""
    frames = []
    st = m.init_state(1)
    seq = list(x[0]) + [None] * m.think
    for t, tok in enumerate(seq):
        d = m.E[x[:, t]] if tok is not None else torch.zeros(1, m.N)
        z_prev, S_prev = st[0], st[1]
        st = m.step(st, d)
        eps = d - torch.einsum("bij,bj->bi", m.eff(S_prev), z_prev)
        gate = m.eta(st[2])[0] / (1 + (m.A @ (z_prev[0] ** 2)))
        frames.append(dict(tok=tok, z=st[0][0].clone(), S=st[1][0].clone(), eps=eps[0].abs().clone(),
                           gate=gate.clone(), dS=(st[1][0] - S_prev[0] * torch.sigmoid(m.lam_raw)[:, None]).abs()))
    p = torch.softmax(m.out(st[0]), 1)[0]
    return frames, p


def lerp(a, b, u):
    return a + (b - a) * u


def col(v, scale=1.0):
    v = max(-1.0, min(1.0, float(v) / scale))
    c = POS if v > 0 else NEG
    a = abs(v)
    return tuple(int(BG[i] + (c[i] - BG[i]) * (0.15 + 0.85 * a)) for i in range(3))


def draw_frame(fr, prev, u, seq, step_i, probs, target, A, smax, title, show_out):
    img = Image.new("RGB", (W_, H_), BG)
    d = ImageDraw.Draw(img, "RGBA")
    d.text((40, 26), "RDM-01 · reflexive dynamical medium", font=FONTB(26), fill=FG)
    d.text((40, 60), title, font=FONT(17), fill=DIM)

    # token strip
    x0 = 40
    for i, t in enumerate(seq):
        name = tok_name(t) if t is not None else "think"
        w = 64 if t is not None else 78
        cur = i == step_i
        past = i < step_i
        fill = (40, 46, 66) if not cur else (255, 150, 60, 230)
        d.rounded_rectangle((x0, 98, x0 + w - 8, 136), 8, fill=fill if (cur or past) else (24, 27, 40))
        d.text((x0 + (w - 8) / 2, 117), name, font=FONTB(18), fill=(10, 10, 14) if cur else (FG if past else DIM), anchor="mm")
        x0 += w

    # ring of units with synapses
    cx, cy, R = 330, 425, 230
    N = fr["z"].shape[0]
    z = lerp(prev["z"], fr["z"], u)
    S = lerp(prev["S"], fr["S"], u)
    pts = [(cx + R * math.cos(2 * math.pi * i / N - math.pi / 2), cy + R * math.sin(2 * math.pi * i / N - math.pi / 2)) for i in range(N)]
    idx = (A > 0).nonzero().tolist()
    for i, j in idx:
        if j <= i:
            continue
        s = float(S[i, j] + S[j, i]) / 2
        a = min(1.0, abs(s) / smax)
        if a < 0.04:
            continue
        c = POS if s > 0 else NEG
        mx, my = (pts[i][0] + pts[j][0]) / 2, (pts[i][1] + pts[j][1]) / 2
        mx, my = lerp(mx, cx, 0.22), lerp(my, cy, 0.22)
        d.line([pts[i], (mx, my), pts[j]], fill=c + (int(40 + 200 * a),), width=1 + int(3 * a))
    for i, (px, py) in enumerate(pts):
        v = float(z[i])
        r = 5 + 7 * abs(v)
        d.ellipse((px - r, py - r, px + r, py + r), fill=col(v), outline=(255, 255, 255, 40))
    d.text((cx, cy - 12), "activity z", font=FONT(16), fill=DIM, anchor="mm")
    d.text((cx, cy + 12), "chords: fast synapses S", font=FONT(14), fill=DIM, anchor="mm")

    # S band heat map (units x neighbour offset)
    bx, by, cw, ch = 640, 190, 22, 5
    d.text((bx, by - 30), "fast synapses S", font=FONTB(17), fill=FG)
    offs = [-4, -3, -2, -1, 1, 2, 3, 4]
    for i in range(N):
        for k, o in enumerate(offs):
            s = float(S[i, (i + o) % N])
            d.rectangle((bx + k * cw, by + i * ch, bx + k * cw + cw - 2, by + i * ch + ch - 1), fill=col(s, smax))

    # surprise and write gate per unit
    ex = 880
    d.text((ex, by - 30), "surprise |ε|", font=FONTB(17), fill=FG)
    d.text((ex + 170, by - 30), "write gate", font=FONTB(17), fill=FG)
    eps = lerp(prev["eps"], fr["eps"], u)
    gate = lerp(prev["gate"], fr["gate"], u)
    emax = 2.5
    for i in range(N):
        e = min(1.0, float(eps[i]) / emax)
        gw = min(1.0, float(gate[i]) / 0.6)
        d.rectangle((ex, by + i * ch, ex + 150 * e, by + i * ch + ch - 1), fill=(255, 210, 90, 200))
        d.rectangle((ex + 170, by + i * ch, ex + 170 + 120 * gw, by + i * ch + ch - 1), fill=(120, 230, 160, 200))

    # output
    ox, oy = 640, 600
    d.text((ox, oy - 34), "readout (linear, from z only)", font=FONTB(17), fill=FG)
    for v in range(8):
        p = float(probs[v]) if show_out else 0.0
        hgt = 70 * p
        c = ACC if v == target else (90, 98, 125)
        d.rectangle((ox + v * 52, oy + 80 - hgt, ox + v * 52 + 40, oy + 80), fill=c)
        d.text((ox + v * 52 + 20, oy + 96), f"v{v}", font=FONT(15), fill=FG if v == target else DIM, anchor="mm")
    if show_out:
        d.text((ox + 440, oy + 40), f"answer v{int(probs.argmax())}  ({float(probs.max()):.2f})", font=FONTB(22),
               fill=ACC if int(probs.argmax()) == target else (255, 110, 110))
    return img


def ladder_png(rows, path):
    """Bar chart of pair-correct (binding) or accuracy, per arm and task, mean with seed range."""
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[(r["task"], r["arm"])].append(r.get("pc", r["acc"]))
    tasks = sorted({t for t, _ in agg}, key=lambda t: list(dict.fromkeys(r["task"] for r in rows)).index(t))
    img = Image.new("RGB", (W_, H_), BG)
    d = ImageDraw.Draw(img, "RGBA")
    d.text((40, 26), "RDM-01 mechanism ladder [DEV, seeds 100–102]", font=FONTB(26), fill=FG)
    d.text((40, 60), "bar = mean, tick = seed range · binding tasks show pair-correct (key-blind = 0)", font=FONT(16), fill=DIM)
    gx, gy, gh = 90, 130, 470
    d.line((gx, gy, gx, gy + gh), fill=DIM); d.line((gx, gy + gh, W_ - 40, gy + gh), fill=DIM)
    for k in range(6):
        yy = gy + gh - gh * k / 5
        d.line((gx - 5, yy, W_ - 40, yy), fill=(255, 255, 255, 18))
        d.text((gx - 10, yy), f"{k / 5:.1f}", font=FONT(14), fill=DIM, anchor="rm")
    palette = [(120, 126, 145), (70, 160, 255), (255, 150, 60), (120, 230, 160), (220, 120, 255), (255, 210, 90)]
    slot = (W_ - 40 - gx) / max(1, len(tasks))
    for ti, t in enumerate(tasks):
        arms = [a for (tt, a) in agg if tt == t]
        bw = min(60, (slot - 30) / max(1, len(arms)))
        for ai, a in enumerate(arms):
            v = agg[(t, a)]
            mean = sum(v) / len(v)
            x = gx + ti * slot + 15 + ai * bw
            c = palette[["A0", "A1", "A2", "A3s", "A3h", "A3s_perturb"].index(a) % 6] if a in ["A0", "A1", "A2", "A3s", "A3h", "A3s_perturb"] else palette[5]
            d.rectangle((x, gy + gh - gh * mean, x + bw - 6, gy + gh), fill=c)
            lo, hi = min(v), max(v)
            mx = x + (bw - 6) / 2
            d.line((mx, gy + gh - gh * lo, mx, gy + gh - gh * hi), fill=FG, width=2)
            d.text((mx, gy + gh + 14), a, font=FONT(13), fill=FG, anchor="mm")
            d.text((mx, gy + gh - gh * mean - 12), f"{mean:.2f}", font=FONT(13), fill=FG, anchor="mm")
        d.text((gx + ti * slot + slot / 2, gy + gh + 44), t, font=FONTB(17), fill=FG, anchor="mm")
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="A3s")
    ap.add_argument("--P", type=int, default=4)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--units", type=int, default=64)
    ap.add_argument("--sub", type=int, default=9, help="interpolated frames per medium step")
    ap.add_argument("--results", default="")
    a = ap.parse_args()
    out = ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)

    m = train(a.arm, a.P, a.steps, 100, a.units)
    g = torch.Generator().manual_seed(7)
    x, y, _ = binding_graded(1, a.P, g)
    frames, probs = record(m, x)
    seq = list(x[0]) + [None] * m.think
    target = int(y[0])
    smax = max(float(f["S"].abs().max()) for f in frames) * 0.6 + 1e-6
    zero = dict(z=torch.zeros_like(frames[0]["z"]), S=torch.zeros_like(frames[0]["S"]),
                eps=torch.zeros_like(frames[0]["eps"]), gate=torch.zeros_like(frames[0]["gate"]))
    q = [tok_name(t) for t in seq if t is not None]
    title = f"binding({a.P}): store {a.P} key→value pairs in fast synapses, then answer the query  " \
            f"[{' '.join(q)}]  → v{target}"
    imgs = []
    for i, fr in enumerate(frames):
        prev = frames[i - 1] if i else zero
        for s in range(a.sub):
            u = (s + 1) / a.sub
            u = u * u * (3 - 2 * u)
            imgs.append(draw_frame(fr, prev, u, seq, i, probs, target, m.A, smax, title, i == len(frames) - 1))
    imgs += [imgs[-1]] * 30  # hold the answer
    gif = out / "rdm01_binding.gif"
    imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=40, loop=0, optimize=True)
    imgs[-1].save(out / "rdm01_binding_final.png")
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(gif), "-movflags", "faststart",
                        "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(out / "rdm01_binding.mp4")])
    print("answer", int(probs.argmax()), "target", target, "frames", len(imgs), "->", gif)
    if a.results:
        rows = [json.loads(line) for line in (ROOT / "results" / f"{a.results}.jsonl").read_text().splitlines() if line.strip()]
        ladder_png(rows, out / "rdm01_ladder.png")
        print("ladder ->", out / "rdm01_ladder.png")


if __name__ == "__main__":
    main()
