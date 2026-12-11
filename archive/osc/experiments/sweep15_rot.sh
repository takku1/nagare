#!/usr/bin/env bash
# Rev15 E27 control: rotation vs scaling action in the real model, per-arm LR grid, 3,000 steps (dev seeds).
cd "$(dirname "$0")/.."
for s in 100 101 102; do
  for k in RBIL15r RBIL15a GX15sa; do
    py -W ignore experiments/run15.py --threads 1 --kinds $k --tasks chain4 --seeds $s --steps 3000 --lrs 0.001,0.003,0.01 --out dev15_rot >> results/logs15/rot_${k}_$s.log 2>&1 &
  done
done
wait; echo ALL DONE
