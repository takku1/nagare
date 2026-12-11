#!/usr/bin/env bash
# Non-commuting SO(4) block action on the query (T-LIMIT iii), dev seeds.
cd "$(dirname "$0")/.."
R="py -W ignore experiments/run15.py --threads 1"
for s in 100 101 102; do
  $R --kinds GX15s4q,GX15sa --tasks tp_heldout --seeds $s --steps 3000 --out dev15_so4 >> results/logs15/so4_tp_$s.log 2>&1 &
  $R --kinds GX15s4q --tasks transform_perm20,chain4,bg4,compose2,role --seeds $s --steps 1000 --out dev15_so4 >> results/logs15/so4_reg_$s.log 2>&1 &
done
wait; echo ALL DONE
