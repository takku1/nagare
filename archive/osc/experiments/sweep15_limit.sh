#!/usr/bin/env bash
# Rev15 T-LIMIT development sweep (dev seeds 100-102). See rev15 §10.3, §21.3.
cd "$(dirname "$0")/.."
R="py -W ignore experiments/run15.py --threads 1"
L=results/logs15
for s in 100 101 102; do
  $R --kinds GX15s,GX15sa,GX15ra,RBIL15,RBIL15a --tasks chain4,chain8,chain12to4,chain12to8 --seeds $s --out dev15_limit_chain >> $L/lim_chain_$s.log 2>&1 &
  $R --kinds GX15sa,GX15ra --tasks chain16,pipeline40,tp_heldout --seeds $s --out dev15_limit_chain >> $L/lim_chain2_$s.log 2>&1 &
  $R --kinds GX15s,GX15s3,GX15sa,GX15sa3,GX15ra --tasks distract16,distract64 --seeds $s --out dev15_limit_dist >> $L/lim_dist_$s.log 2>&1 &
  $R --kinds GX15s,GX15sa --tasks recallmix240 --seeds $s --out dev15_limit_len >> $L/lim_len_$s.log 2>&1 &
  $R --kinds GX15sa,GX15ra,GX15sa3 --tasks role,kk,compose2,compose2_opkey,bg4,transform20,transform_perm20 --seeds $s --out dev15_limit_reg >> $L/lim_reg_$s.log 2>&1 &
done
wait; echo ALL DONE
